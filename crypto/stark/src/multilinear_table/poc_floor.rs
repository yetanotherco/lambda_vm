//! Timing stand-in for the CLI's repeated verification of one proof file.

use std::any::Any;
use std::cell::{Cell, RefCell};

use math::field::{element::FieldElement, traits::IsField};
use multilinear::Error;

thread_local! {
    static IN_LAST_CHECK: Cell<bool> = const { Cell::new(false) };
    static SAMPLE: RefCell<Option<Sample>> = const { RefCell::new(None) };
}

struct Sample {
    values: Vec<Box<dyn Any>>,
    cursor: usize,
    replay: bool,
}

/// The evaluations from one successful verification, keyed by the proof's
/// digest. All repetitions in the CLI use the same ELF and verifier options.
#[derive(Default)]
pub struct ColumnEvaluations {
    file: Option<[u8; 32]>,
    values: Vec<Box<dyn Any>>,
}

impl ColumnEvaluations {
    pub fn measure<T, E>(
        &mut self,
        file: [u8; 32],
        verify: impl FnOnce() -> Result<T, E>,
    ) -> (Result<T, E>, usize) {
        let replay = self.file.take() == Some(file);
        let values = std::mem::take(&mut self.values);
        let sample = Sample {
            values: if replay { values } else { Vec::new() },
            cursor: 0,
            replay,
        };
        SAMPLE.with(|slot| {
            assert!(slot.replace(Some(sample)).is_none());
            let verdict = verify();
            let sample = slot.take().expect("verification floor sample");
            if verdict.is_ok() {
                assert_eq!(sample.cursor, sample.values.len());
                self.file = Some(file);
                self.values = sample.values;
            }
            (verdict, sample.cursor)
        })
    }
}

/// Scope the stand-in to the last W-LFM proof check on the caller's thread.
pub fn last_check<T>(check: impl FnOnce() -> T) -> T {
    struct Restore<'a>(&'a Cell<bool>, bool);

    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }

    IN_LAST_CHECK.with(|active| {
        let _restore = Restore(active, active.replace(true));
        check()
    })
}

pub(super) fn evaluate<E: IsField + 'static>(
    point: &[FieldElement<E>],
    evaluate: impl FnOnce() -> Result<Vec<FieldElement<E>>, Error>,
) -> Result<Vec<FieldElement<E>>, Error> {
    if !IN_LAST_CHECK.get() {
        return evaluate();
    }
    SAMPLE.with_borrow_mut(|slot| {
        let Some(sample) = slot else {
            return evaluate();
        };
        let values = if sample.replay {
            let (kept_point, values) = sample.values[sample.cursor]
                .downcast_ref::<(Vec<FieldElement<E>>, Vec<FieldElement<E>>)>()
                .expect("verification floor field type changed");
            assert_eq!(kept_point, point, "verification floor point changed");
            values.clone()
        } else {
            let values = evaluate()?;
            sample.values.push(Box::new((point.to_vec(), values.clone())));
            values
        };
        sample.cursor += 1;
        Ok(values)
    })
}
