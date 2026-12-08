//! One front-loaded sumcheck over polynomials of different arities (SWIRL Protocol 2.7.3).
//!
//! Polynomial `t` has `n_t` variables and weight `w_t`. It is padded virtually
//! to `n_max` by the product of the variables it lacks:
//!
//! ```text
//! f̃_t(X) = f_t(X_{<n_t}) · Π_{j ≥ n_t} X_j
//! ```
//!
//! which sums over the cube to exactly `Σ f_t` — only the all-ones corner of the
//! padding survives — so the batched claim is `Σ_t w_t·claim_t` with no scaling.
//! The first `n_t` rounds bind `f_t`'s own variables, so its point is the
//! PREFIX `r_{<n_t}` of the shared one. After that its round polynomial is
//! `v_t·Π_{n_t ≤ j' < j} r_{j'}·X`, linear in `X`, with `v_t = f_t(r_{<n_t})`.
//!
//! The verifier's last step is the caller's: the residual must be
//! `Σ_t w_t·f_t(r_{<n_t})·Π_{j ≥ n_t} r_j` ([`padding_product`]).
//!
//! Soundness: SWIRL Thm 4.1.1 (the RBR error of a front-loaded batch is that of
//! the tallest sumcheck), so each round costs `degree/|F|`.

use crypto::fiat_shamir::is_transcript::IsTranscript;
use math::field::{element::FieldElement, traits::IsField};

use crate::{
    Error,
    poly::SumcheckPolynomial,
    sumcheck::{RoundProof, SumcheckProof, round_evaluations},
};

/// `Π_{j = vars}^{n_max − 1} point_j`: what a polynomial of `vars` variables
/// is padded by at `point` (one when it is the tallest).
pub fn padding_product<F: IsField>(point: &[FieldElement<F>], vars: usize) -> FieldElement<F> {
    point
        .iter()
        .skip(vars)
        .fold(FieldElement::one(), |acc, r| acc * r)
}

/// One polynomial's side of a front-loaded batch: its round messages on
/// demand, bound by the batch's shared challenges.
///
/// The host's is any [`SumcheckPolynomial`]; a device-resident table brings
/// its own (the fused zerocheck's stepper), and the batch cannot tell them
/// apart — which is what makes a device proof the host reference's bytes.
pub trait RoundStepper<F: IsField> {
    /// Variables left to bind.
    fn num_vars(&self) -> usize;
    /// The degree of its round polynomials.
    fn degree(&self) -> usize;
    /// This round's polynomial at `1..=degree` (`degree` at least its own).
    fn round(&mut self, degree: usize) -> Result<Vec<FieldElement<F>>, Error>;
    /// Binds this round's variable to `r`.
    fn bind(&mut self, r: &FieldElement<F>) -> Result<(), Error>;
    /// Its value once every variable is bound.
    fn value(&self) -> Result<FieldElement<F>, Error>;
    /// Queues this round's work on a device without waiting for it; the
    /// batch queues every table's before reading any back, so a round costs
    /// one wait rather than one a table.
    fn prefetch(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

/// A host polynomial's rounds: [`round_evaluations`] and a fold, as the
/// plain sumcheck runs them.
macro_rules! host_stepper {
    ($($ty:ty),*) => {$(
        impl<F> RoundStepper<F> for $ty
        where
            F: IsField + 'static,
            FieldElement<F>: Send + Sync,
        {
            fn num_vars(&self) -> usize {
                SumcheckPolynomial::num_vars(self)
            }

            fn degree(&self) -> usize {
                SumcheckPolynomial::degree(self)
            }

            fn round(&mut self, degree: usize) -> Result<Vec<FieldElement<F>>, Error> {
                Ok(round_evaluations(self, degree, false))
            }

            fn bind(&mut self, r: &FieldElement<F>) -> Result<(), Error> {
                self.fix_first_variable(r)
            }

            fn value(&self) -> Result<FieldElement<F>, Error> {
                if SumcheckPolynomial::num_vars(self) != 0 {
                    return Err(Error::VariableCountMismatch {
                        expected: 0,
                        got: SumcheckPolynomial::num_vars(self),
                    });
                }
                Ok(self.eval_at_index(0))
            }
        }
    )*};
}

host_stepper!(
    crate::batch::Batched<'_, F>,
    crate::virtual_poly::VirtualPolynomial<F>
);

/// The combined host rule program being built by a table's scoped worker.
pub struct ScopedBatch<'a, E: IsField> {
    pub degree: usize,
    pub program: std::thread::ScopedJoinHandle<'a, Result<crate::program::Program<E>, Error>>,
}

impl<'a, E: IsField + 'static> ScopedBatch<'a, E> {
    fn finish(
        self,
        factors: Vec<crate::mle::Mle<E>>,
    ) -> Result<crate::batch::Batched<'a, E>, Error> {
        let program = match self.program.join() {
            Ok(program) => program?,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        let mut batched = crate::batch::Batched::from_program(self.degree, program);
        batched.adopt(factors)?;
        Ok(batched)
    }
}

/// The table's rules supplied at setup or built during its device rounds.
pub enum TableRules<'a, E: IsField> {
    Immediate(Vec<crate::batch::Rule<'a, E>>),
    Scoped(ScopedBatch<'a, E>),
}

/// One table's rule in the batched constraint sumcheck. Device rounds fold
/// the resident factors down to the crossover, then the host continues
/// on those factors. Both paths send the same round polynomials.
pub enum TableRounds<'a, E: IsField> {
    Host(crate::batch::Batched<'a, E>),
    #[cfg(feature = "cuda")]
    Fused {
        stepper: Option<Box<crate::gpu_fused::FusedStepper<'a, E>>>,
        /// The batch adopts the factors at the crossover.
        batched: Option<crate::batch::Batched<'a, E>>,
        /// A pending batch joins when the device hands back its factors.
        scoped: Option<ScopedBatch<'a, E>>,
        degree: usize,
        /// Variables left to bind.
        vars: usize,
        /// The program is a long one ([`crate::gpu_fused::TailTimes`]'s `[1]`).
        long: bool,
    },
}

/// A table's rounds with the card's grid pass queued
/// ([`TableRounds::queue_with_rules`]): ready already on the host, or the fused
/// stepper with what the host needs should the read-back decline.
pub enum QueuedRounds<'a, E: IsField, P> {
    Ready(TableRounds<'a, E>),
    #[cfg(feature = "cuda")]
    Fused(Box<QueuedFused<'a, E, P>>),
    /// No card: nothing is ever queued.
    #[cfg(not(feature = "cuda"))]
    #[doc(hidden)]
    Never(std::convert::Infallible, std::marker::PhantomData<P>),
}

/// [`QueuedRounds::Fused`]'s parts.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub struct QueuedFused<'a, E: IsField, P> {
    stepper: crate::gpu_fused::QueuedStepper<'a, E>,
    rules: TableRules<'a, E>,
    lambdas: Vec<FieldElement<E>>,
    degree: usize,
    num_vars: usize,
    weights: Vec<Vec<FieldElement<E>>>,
    factors: P,
}

impl<'a, E, P> QueuedRounds<'a, E, P>
where
    E: IsField + 'static,
    FieldElement<E>: Send + Sync,
    P: FnOnce() -> Result<Vec<crate::mle::Mle<E>>, Error>,
{
    /// Reads the grid pass back and makes the table's rounds; a read the card
    /// declines makes the host's, as [`TableRounds::new_with_rules`].
    pub fn finish(self) -> Result<TableRounds<'a, E>, Error> {
        match self {
            Self::Ready(rounds) => Ok(rounds),
            #[cfg(not(feature = "cuda"))]
            Self::Never(never, _) => match never {},
            #[cfg(feature = "cuda")]
            Self::Fused(queued) => {
                let QueuedFused {
                    stepper,
                    rules,
                    lambdas,
                    degree,
                    num_vars,
                    weights,
                    factors,
                } = *queued;
                match stepper.finish() {
                    Ok(Ok(stepper)) => {
                        crate::whir_split::bump(&crate::whir_split::ZC_FUSED);
                        let (batched, scoped) = match rules {
                            TableRules::Immediate(rules) => (
                                Some(crate::batch::Batched::new(Vec::new(), rules, lambdas)?),
                                None,
                            ),
                            TableRules::Scoped(scoped) => (None, Some(scoped)),
                        };
                        let long = stepper.long();
                        Ok(TableRounds::Fused {
                            stepper: Some(Box::new(stepper)),
                            batched,
                            scoped,
                            degree,
                            vars: num_vars,
                            long,
                        })
                    }
                    Ok(Err(error)) => Err(error),
                    Err(decline) => {
                        crate::gpu_fused::note_decline();
                        crate::whir_split::bump(&crate::whir_split::ZC_FUSED_DECLINED);
                        let weights: Vec<&[FieldElement<E>]> =
                            weights.iter().map(Vec::as_slice).collect();
                        let rounds = TableRounds::host(rules, lambdas, &weights, factors)?;
                        if crate::gpu_fused::worth_fused_rounds(num_vars) {
                            decline.note_host(num_vars);
                        }
                        Ok(rounds)
                    }
                }
            }
        }
    }
}

impl<'a, E> TableRounds<'a, E>
where
    E: IsField + 'static,
    FieldElement<E>: Send + Sync,
{
    /// A table's rounds, on its device factors — or its base columns on the
    /// card, `columns`, when nothing was lifted — when the fused rounds take
    /// them, else on the host over `factors()` and the weights built from
    /// their points, one `eq` factor a point, in order.
    ///
    /// `claim` is the table's own `Σ λ^j·claim_j` — what the fused rounds
    /// carry to reconstruct `A(1)`. The fused rounds take a zerocheck and
    /// one or two buses, with two rules per bus.
    #[allow(clippy::too_many_arguments)]
    pub fn new<B, P>(
        rules: Vec<crate::batch::Rule<'a, E>>,
        lambdas: Vec<FieldElement<E>>,
        claim: &FieldElement<E>,
        weights: &[&[FieldElement<E>]],
        num_vars: usize,
        device: Option<&'a crate::gpu::DeviceFactors>,
        columns: Option<&'a crate::gpu::ColumnFactors>,
        fused: Option<crate::gpu_fused::FusedInput<'_, B, E>>,
        factors: P,
    ) -> Result<Self, Error>
    where
        B: IsField + math::field::traits::IsSubFieldOf<E> + 'static,
        P: FnOnce() -> Result<Vec<crate::mle::Mle<E>>, Error>,
    {
        Self::new_with_rules(
            TableRules::Immediate(rules),
            lambdas,
            claim,
            weights,
            num_vars,
            device,
            columns,
            fused,
            factors,
        )
    }

    /// Start the device rounds from the static rule degree. If setup declines,
    /// join a pending batch immediately, before the host runs its first round.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_rules<B, P>(
        rules: TableRules<'a, E>,
        lambdas: Vec<FieldElement<E>>,
        claim: &FieldElement<E>,
        weights: &[&[FieldElement<E>]],
        num_vars: usize,
        device: Option<&'a crate::gpu::DeviceFactors>,
        columns: Option<&'a crate::gpu::ColumnFactors>,
        fused: Option<crate::gpu_fused::FusedInput<'_, B, E>>,
        factors: P,
    ) -> Result<Self, Error>
    where
        B: IsField + math::field::traits::IsSubFieldOf<E> + 'static,
        P: FnOnce() -> Result<Vec<crate::mle::Mle<E>>, Error>,
    {
        Self::queue_with_rules(
            rules, lambdas, claim, weights, num_vars, device, columns, fused, factors,
        )?
        .finish()
    }

    /// [`new_with_rules`](Self::new_with_rules) with the card's grid pass
    /// queued and not read back: the batched argue queues every table's, each
    /// on its own stream, before it finishes any ([`QueuedRounds::finish`]),
    /// so the grid passes run side by side. The rounds are the same.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_with_rules<B, P>(
        rules: TableRules<'a, E>,
        lambdas: Vec<FieldElement<E>>,
        claim: &FieldElement<E>,
        weights: &[&[FieldElement<E>]],
        num_vars: usize,
        device: Option<&'a crate::gpu::DeviceFactors>,
        columns: Option<&'a crate::gpu::ColumnFactors>,
        fused: Option<crate::gpu_fused::FusedInput<'_, B, E>>,
        factors: P,
    ) -> Result<QueuedRounds<'a, E, P>, Error>
    where
        B: IsField + math::field::traits::IsSubFieldOf<E> + 'static,
        P: FnOnce() -> Result<Vec<crate::mle::Mle<E>>, Error>,
    {
        // The fused rounds read the lifted factors when a device holds them,
        // else the table's base columns where they lie (no lift).
        #[cfg(feature = "cuda")]
        let source = fused.as_ref().and_then(|_| {
            device
                .map(crate::gpu_fused::FusedSource::Lifted)
                .or(columns.map(crate::gpu_fused::FusedSource::Columns))
        });
        #[cfg(feature = "cuda")]
        let decline = if let (Some(source), Some(input)) = (source, fused.as_ref())
            && crate::gpu_fused::argue_fused()
        {
            let degree = match &rules {
                TableRules::Immediate(rules) => crate::batch::degree_of(rules),
                TableRules::Scoped(scoped) => scoped.degree,
            };
            let check = crate::gpu_fused::argue_fused_xcheck();
            match crate::gpu_fused::FusedStepper::queue(
                source,
                input,
                &lambdas,
                claim,
                degree.max(1),
                check,
            ) {
                Ok(Ok(stepper)) => {
                    return Ok(QueuedRounds::Fused(Box::new(QueuedFused {
                        stepper,
                        rules,
                        lambdas,
                        degree,
                        num_vars,
                        weights: weights.iter().map(|w| w.to_vec()).collect(),
                        factors,
                    })));
                }
                Ok(Err(error)) => return Err(error),
                Err(decline) => {
                    crate::gpu_fused::note_decline();
                    crate::whir_split::bump(&crate::whir_split::ZC_FUSED_DECLINED);
                    Some(decline)
                }
            }
        } else {
            fused
                .as_ref()
                .filter(|_| crate::gpu_fused::argue_fused())
                .map(|_| crate::gpu_fused::ZerocheckDecline::no_factors())
        };
        let _ = (device, columns, &fused, claim);
        let rounds = Self::host(rules, lambdas, weights, factors)?;
        #[cfg(feature = "cuda")]
        if let Some(decline) = decline
            && crate::gpu_fused::worth_fused_rounds(num_vars)
        {
            decline.note_host(num_vars);
        }
        let _ = num_vars;
        Ok(QueuedRounds::Ready(rounds))
    }

    /// The host's rounds over `factors()` and one `eq` factor a weight point.
    fn host<P>(
        rules: TableRules<'a, E>,
        lambdas: Vec<FieldElement<E>>,
        weights: &[&[FieldElement<E>]],
        factors: P,
    ) -> Result<Self, Error>
    where
        P: FnOnce() -> Result<Vec<crate::mle::Mle<E>>, Error>,
    {
        let mut polys = factors()?;
        for weight in weights {
            polys.push(crate::eq::eq_mle(weight)?);
        }
        let batched = match rules {
            TableRules::Immediate(rules) => crate::batch::Batched::new(polys, rules, lambdas)?,
            TableRules::Scoped(scoped) => scoped.finish(polys)?,
        };
        Ok(Self::Host(batched))
    }

    /// Every factor slot, once all are bound: the trace's, then the weights.
    pub fn polys(&self) -> &[crate::mle::Mle<E>] {
        match self {
            Self::Host(batched) => batched.polys(),
            #[cfg(feature = "cuda")]
            Self::Fused { batched, .. } => batched.as_ref().map_or(&[], |b| b.polys()),
        }
    }

    /// Whether the card runs its rounds.
    pub fn on_device(&self) -> bool {
        match self {
            Self::Host(_) => false,
            #[cfg(feature = "cuda")]
            Self::Fused { .. } => true,
        }
    }

    /// Whether this table's fused grid pass walked the root subsets.
    pub fn grid_was_split(&self) -> bool {
        match self {
            Self::Host(_) => false,
            #[cfg(feature = "cuda")]
            Self::Fused { stepper, .. } => stepper
                .as_deref()
                .is_some_and(crate::gpu_fused::FusedStepper::grid_was_split),
        }
    }
}

impl<E> RoundStepper<E> for TableRounds<'_, E>
where
    E: IsField + 'static,
    FieldElement<E>: Send + Sync,
{
    fn num_vars(&self) -> usize {
        match self {
            Self::Host(batched) => SumcheckPolynomial::num_vars(batched),
            #[cfg(feature = "cuda")]
            Self::Fused { vars, .. } => *vars,
        }
    }

    fn degree(&self) -> usize {
        match self {
            Self::Host(batched) => SumcheckPolynomial::degree(batched),
            #[cfg(feature = "cuda")]
            Self::Fused { degree, .. } => *degree,
        }
    }

    fn round(&mut self, degree: usize) -> Result<Vec<FieldElement<E>>, Error> {
        match self {
            Self::Host(batched) => Ok(round_evaluations(batched, degree, false)),
            #[cfg(feature = "cuda")]
            Self::Fused {
                stepper,
                batched,
                long,
                ..
            } => match stepper {
                None => {
                    let tick = std::time::Instant::now();
                    let batched = batched.as_ref().expect("host tail has a batch");
                    let out = round_evaluations(batched, degree, false);
                    let (long, spent) = (usize::from(*long), tick.elapsed().as_secs_f64());
                    crate::gpu_fused::note_tail(|tail| {
                        tail.host_rounds[long] += 1;
                        tail.host[long] += spent;
                    });
                    Ok(out)
                }
                Some(stepper) => {
                    let g = stepper.message()?;
                    if g.len() > degree {
                        return Err(Error::RoundDegreeMismatch {
                            round: 0,
                            expected: degree,
                            got: g.len(),
                        });
                    }
                    // Past its own degree the message is the same polynomial,
                    // read at more nodes: `g(0)` from the claim, then
                    // interpolation.
                    let mut all = Vec::with_capacity(g.len() + 1);
                    all.push(stepper.claim() - &g[0]);
                    all.extend(g.iter().cloned());
                    let mut out = g;
                    for node in out.len() + 1..=degree {
                        out.push(crate::sumcheck::interpolate(
                            &all,
                            &FieldElement::<E>::from(node as u64),
                        ));
                    }
                    Ok(out)
                }
            },
        }
    }

    fn bind(&mut self, r: &FieldElement<E>) -> Result<(), Error> {
        match self {
            Self::Host(batched) => batched.fix_first_variable(r),
            #[cfg(feature = "cuda")]
            Self::Fused {
                stepper,
                batched,
                scoped,
                vars,
                long,
                ..
            } => {
                *vars -= 1;
                match stepper.as_mut() {
                    None => {
                        let tick = std::time::Instant::now();
                        let out = batched
                            .as_mut()
                            .expect("host tail has a batch")
                            .fix_first_variable(r);
                        let (long, spent) = (usize::from(*long), tick.elapsed().as_secs_f64());
                        crate::gpu_fused::note_tail(|tail| tail.host[long] += spent);
                        out
                    }
                    Some(on_card) => {
                        on_card.bind(r)?;
                        if on_card.rounds_left() == 0 {
                            let (factors, _) = stepper
                                .take()
                                .ok_or(Error::DeviceFailed { stage: "fused" })?
                                .into_factors()?;
                            if let Some(scoped) = scoped.take() {
                                *batched = Some(scoped.finish(factors)?);
                            } else {
                                batched.as_mut().expect("immediate batch").adopt(factors)?;
                            }
                        }
                        Ok(())
                    }
                }
            }
        }
    }

    fn prefetch(&mut self) -> Result<(), Error> {
        match self {
            Self::Host(_) => Ok(()),
            #[cfg(feature = "cuda")]
            Self::Fused { stepper, .. } => match stepper {
                Some(stepper) => stepper.prefetch(),
                None => Ok(()),
            },
        }
    }

    fn value(&self) -> Result<FieldElement<E>, Error> {
        if RoundStepper::num_vars(self) != 0 {
            return Err(Error::VariableCountMismatch {
                expected: 0,
                got: RoundStepper::num_vars(self),
            });
        }
        let batched = match self {
            Self::Host(batched) => batched,
            #[cfg(feature = "cuda")]
            Self::Fused { batched, .. } => batched.as_ref().expect("host tail has a batch"),
        };
        Ok(batched.eval_at_index(0))
    }
}

/// ⛔ A FAULT for the negative test: the named polynomial is padded the `2^Δ`
/// way — constant in the variables it lacks, its round polynomial `v·2^{rest}` —
/// which is a different batch than the one the verifier checks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[doc(hidden)]
pub struct PaddingFault {
    pub scaled: Option<usize>,
}

/// Proves `Σ_t w_t·Σ_x f̃_t(x)` over `n_max = max_t n_t` rounds of `degree`,
/// on the host, leaving every polynomial bound at its own prefix of the point.
///
/// `degree` must bound every polynomial's (and be at least one, for the
/// padding's `X`). The caller has absorbed the claims and drawn the weights.
pub fn prove<F, T, P>(
    polys: &mut [P],
    weights: &[FieldElement<F>],
    degree: usize,
    transcript: &mut T,
) -> Result<(SumcheckProof<F>, Vec<FieldElement<F>>), Error>
where
    F: IsField + 'static,
    T: IsTranscript<F>,
    P: RoundStepper<F>,
{
    prove_with(polys, weights, degree, transcript, PaddingFault::default())
}

/// [`prove`], with a fault armed only by the negative test.
#[doc(hidden)]
pub fn prove_with<F, T, P>(
    polys: &mut [P],
    weights: &[FieldElement<F>],
    degree: usize,
    transcript: &mut T,
    fault: PaddingFault,
) -> Result<(SumcheckProof<F>, Vec<FieldElement<F>>), Error>
where
    F: IsField + 'static,
    T: IsTranscript<F>,
    P: RoundStepper<F>,
{
    if polys.len() != weights.len() {
        return Err(Error::VariableCountMismatch {
            expected: polys.len(),
            got: weights.len(),
        });
    }
    let degree = degree.max(1);
    if let Some(p) = polys.iter().find(|p| p.degree() > degree) {
        return Err(Error::RoundDegreeMismatch {
            round: 0,
            expected: degree,
            got: p.degree(),
        });
    }
    let rounds = polys.iter().map(|p| p.num_vars()).max().unwrap_or(0);
    let steps: Vec<FieldElement<F>> = (1..=degree)
        .map(|t| FieldElement::<F>::from(t as u64))
        .collect();
    // Per polynomial, once bound: its value, times the challenges drawn since.
    let mut done: Vec<Option<FieldElement<F>>> = vec![None; polys.len()];
    let mut proofs = Vec::with_capacity(rounds);
    let mut point = Vec::with_capacity(rounds);

    for j in 0..rounds {
        for poly in polys.iter_mut() {
            if poly.num_vars() > 0 {
                poly.prefetch()?;
            }
        }
        let mut sent = vec![FieldElement::<F>::zero(); degree];
        for (t, (poly, weight)) in polys.iter_mut().zip(weights).enumerate() {
            if poly.num_vars() > 0 {
                let own = poly.round(degree)?;
                if own.len() != degree {
                    return Err(Error::RoundDegreeMismatch {
                        round: j,
                        expected: degree,
                        got: own.len(),
                    });
                }
                for (s, v) in sent.iter_mut().zip(&own) {
                    *s += weight * v;
                }
                continue;
            }
            let value = match &done[t] {
                Some(value) => value.clone(),
                None => {
                    let value = poly.value()?;
                    done[t] = Some(value.clone());
                    value
                }
            };
            if fault.scaled == Some(t) {
                let rest = FieldElement::<F>::from(1u64 << (rounds - 1 - j));
                for s in sent.iter_mut() {
                    *s += weight * &value * &rest;
                }
                continue;
            }
            for (s, x) in sent.iter_mut().zip(&steps) {
                *s += weight * &value * x;
            }
        }
        for e in &sent {
            transcript.append_field_element(e);
        }
        let r: FieldElement<F> = transcript.sample_field_element();
        for (t, poly) in polys.iter_mut().enumerate() {
            if poly.num_vars() > 0 {
                poly.bind(&r)?;
            } else if let Some(value) = done[t].as_mut() {
                *value *= &r;
            }
        }
        proofs.push(RoundProof { evaluations: sent });
        point.push(r);
    }
    Ok((SumcheckProof { rounds: proofs }, point))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        mle::Mle,
        sumcheck,
        virtual_poly::{Term, VirtualPolynomial},
    };
    use crypto::fiat_shamir::default_transcript::DefaultTranscript;
    use math::field::goldilocks::GoldilocksField as F;

    type FE = FieldElement<F>;

    fn transcript() -> DefaultTranscript<F> {
        DefaultTranscript::<F>::new(b"front-loaded-test")
    }

    fn pseudo_mle(n: usize, seed: u64) -> Mle<F> {
        Mle::new(
            (0..(1u64 << n))
                .map(|i| FE::from((i.wrapping_mul(6364136223846793005).wrapping_add(seed)) >> 11))
                .collect(),
        )
        .unwrap()
    }

    /// `a·b·c` over `n` variables — degree three.
    fn cubic(n: usize, seed: u64) -> VirtualPolynomial<F> {
        VirtualPolynomial::new(
            vec![
                pseudo_mle(n, seed),
                pseudo_mle(n, seed + 1),
                pseudo_mle(n, seed + 2),
            ],
            vec![Term::new(FE::one(), vec![0, 1, 2])],
        )
        .unwrap()
    }

    fn run(heights: &[usize], fault: PaddingFault) -> Result<(), String> {
        let polys: Vec<VirtualPolynomial<F>> = heights
            .iter()
            .enumerate()
            .map(|(t, &n)| cubic(n, 7 * t as u64))
            .collect();
        let weights: Vec<FE> = (0..heights.len()).map(|t| FE::from(3 + t as u64)).collect();
        let claim = polys
            .iter()
            .zip(&weights)
            .fold(FE::zero(), |acc, (p, w)| acc + w * p.sum_over_hypercube());
        let n_max = heights.iter().copied().max().unwrap_or(0);

        let mut bound = polys.clone();
        let (proof, point) = prove_with(&mut bound, &weights, 3, &mut transcript(), fault)
            .map_err(|e| format!("{e:?}"))?;
        let checked = sumcheck::verify(&proof, claim, n_max, 3, &mut transcript())
            .map_err(|e| format!("{e:?}"))?;
        assert_eq!(checked.point, point);
        let want = polys
            .iter()
            .zip(&weights)
            .zip(heights)
            .fold(FE::zero(), |acc, ((p, w), &n)| {
                acc + w * p.evaluate(&point[..n]).unwrap() * padding_product(&point, n)
            });
        // What the prover's own bound polynomials say agrees with the direct
        // evaluation at the prefix.
        for ((b, p), &n) in bound.iter().zip(&polys).zip(heights) {
            assert_eq!(b.eval_at_index(0), p.evaluate(&point[..n]).unwrap());
        }
        if want == checked.expected_evaluation {
            Ok(())
        } else {
            Err("residual".into())
        }
    }

    /// Polynomials of different heights, one with no variables, batched into
    /// one sumcheck: the residual is each at its prefix, padded by the rest.
    #[test]
    fn polynomials_of_different_heights_batch_front_loaded() {
        run(&[4, 1, 0, 4, 2], PaddingFault::default()).unwrap();
        run(&[3], PaddingFault::default()).unwrap();
        run(&[0, 0], PaddingFault::default()).unwrap();
    }

    /// A prover padding one short polynomial the `2^Δ` way is refused.
    #[test]
    fn a_polynomial_padded_by_scaling_is_refused() {
        assert_eq!(
            run(&[4, 1, 4], PaddingFault { scaled: Some(1) }),
            Err("residual".into())
        );
    }
}
