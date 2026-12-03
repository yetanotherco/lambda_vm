#import "/meta.typ": et, aside, rj

// Spaces and instances
#let (programSpace, program, splitPrograms) = ($cal(F)$, $f$, $F$)
#let (inputSpace, input) = ($II$, $bb(i)$)
#let (instanceSpace, instance, instance2) = ($XX$, $bb(x)$, $bb(y)$)
#let (witnessSpace, witness) = ($WW$, $bb(w)$)
#let (proofSpace, proof) = ($bb(Pi)$, $pi$)
#let (record, recordSpace) = ($bb(r)$, $Re$)
#let inputMap = $d$

#let (commitmentSpace, commitment) = ($cal(C)$, $bb(c)$)
#let commit(x) = $dash(#x)$
#let comm(x) = $commit(#x)$
#let comm2(x) = $hat(#x)$
#let cksum = math.serif("cksum")

#let hash = $H$

#let relation = $cal(R)$
#let language = $cal(L)$

#let verifierSpace = $cal(V)$
#let (prove, verify) = ($italic(p)$, $italic(v)$)
#let recurse = $nu$
#let bin = $sans("bin")$
#let fld = $sans("fld")$
#let vbin = $verify_bin$
#let vfld = $verify_fld$

// Mathematical symbols
#let (zero, one) = ($0$, $1$)
#let iff = $arrow.double.l.r$
#let implies = $arrow.double.r$
#let prob = $PP$
#let to = math.arrow.r

// #set list(marker: [---])
#rj[Context and motivation]

= Definitions
For an NP language $language$, we let $relation_language$ (or just $relation$ if the language is clear from context),
denote a set of instance-witness pairs $(instance, witness)$ such that $instance in language iff exists witness: (instance, witness) in relation_language$.
A proof system $(prove, verify)$ for a relation $relation$ consists of two functions $prove(instance, witness) mapsto proof$ and $verify(instance, proof) mapsto (instance in^? language)$,
where we assume the proof system to be complete and sound.

= Splitting programs
Let $BB := { zero, one }$ denote the boolean set and let 
$programSpace_inputSpace := {program: inputSpace to BB}$ denote 
the set of decision functions on $inputSpace$.
We wish to decompose a function $program in programSpace_inputSpace$ into separate parts $program_i$ such that
the original function outputs $one$ if and only if all individual parts $program_i$ output $one$.
For a function $program in programSpace_inputSpace$, we define a _split of $program$_ to be the pair $(splitPrograms, inputMap)$,
where $splitPrograms subset.eq {(program_i, inputMap_i) | program_i in programSpace_inputSpace, inputMap_i : inputSpace -> inputSpace}$, such that:
$ 
program compose inputMap = display(product_((program_i, inputMap_i) in splitPrograms)) program_(i) compose inputMap_(i).
$
Here, the maps $inputMap$ and $inputMap_i$ are introduced to enable working with languages that, while not containing the exact same strings,
represent the same underlying concepts.
For instance, in the context of this specification, one may consider a language such as "RISC-V ELF binaries that output exactly the number 42",
which would contain very large strings, but is morally equivalent to the language of short fixed-length strings "the sha256 hash of a RISC-V ELF binary that outputs exactly the number 42".
Different decision functions (or later, proof systems) may benefit from different representations or digests of the same concept,
so that is integrated through these functions.

== Proofs for split programs
A split of a decision function can equivalently be interpreted as defining a language
by the intersection of a set of other languages $language = inter.big_i { inputMap(input) | inputMap_(i)(input) in language_i}$.
In that spirit, we wish to construct a proof system $(prove, verify)$ for a decision function $program in programSpace_inputSpace$
from proof systems $(prove_i, verify_i)$ for a split $({(program_i, inputMap_i)}_i, inputMap)$ of $program$ and a proof system
$(prove_inputMap, verify_inputMap)$ for the $inputMap$ relation.

Letting the combined proof be the concatenations of the individual proofs for the split functions is a promising start,
but it fails to account for the $inputMap$ and $inputMap_i$ maps.
To address this insufficiency, we additionally need to prove that each $prove_i$ received an instance from the same input to $inputMap_i$.
We do this by introducing a _checksum_ $cksum(x)$, and assuming derived proof systems $(prove'_(i), verify'_(i))$
for the languages $language'_i = {(inputMap_(i)(input) || cksum(input)) | inputMap_(i)(input) in language_i}$ where we can verify that the instance matches a given checksum.#footnote[
  These derived proof systems are in general not guaranteed to be close to the original proof system, but in most cases, including those we care about, they can be.
]
Now we can write $
prove(instance, (input, (witness_i)_i)) &= (cksum(input), prove_(inputMap)(instance, input), (inputMap_(i)(input), prove_(inputMap_i)(inputMap_(i)(input), input), prove'_(i)(inputMap_(i)(input), witness_i))_i)\
verify(instance, s, proof_inputMap, (instance_i, proof_(inputMap_i), proof_i)_i) &= and.big_i (verify_(inputMap_i)(instance_i, proof_(inputMap_i)) and verify'_(i)(instance_i || s, proof_i)) and verify_(inputMap)(instance, proof_inputMap)
$
and, depending on the choice of checksum, be confident that the sub-proofs all attest to the same instance.
Hence, $(prove, verify)$, as defined, is itself a valid proof system proving membership of the intersection language $language$.

#rj[Can we integrate the checksum into the $inputMap$ functions?]
For practical instantiations, where we let the $inputMap_i$ maps be a succinct commitment to the witness that is used by $(prove'_i, verify'_i)$,
the purpose of $proof_(inputMap_i)$ is subsumed directly by $proof_i$, and needs not be separately proven or verified.
By choosing $inputMap = (inputMap_i)_i$, and hence $instance = (instance_0, instance_1, ...)$, we can simplify further, and not require a separate $proof_d$ either.
Such a simplified proof system would look as follows.
$
  prove((instance_i)_i, (witness_i)_i) &= (cksum(input), (prove'_(i)(instance_i, witness_i))_i)\
  verify((instance_i)_i, s, (proof_i)_i) &= and.big_i verify'_(i)(instance_i || s, proof_i).
$


= Proof recursion
Consider a succinct proof system $(prove, verify)$ for the language $language = {(comm(program), input) | program in programSpace_inputSpace, input in inputSpace, program(input) = 1}$,
where $comm(program) in commitmentSpace$ is a short digest or identifier for $program$.
Then we can define the function $recurse(comm(program), input)$ to decide whether there exists a proof $pi = prove(comm(program), input, witness)$ such that $verify(comm(program), input, pi) = 1$.
As such $(comm(recurse), comm(program), input) in language$,#footnote[
  Technically, it is $(comm(recurse), (comm(program), input))$, but we flatten this notation in an attempt to preserve readability.
]
and it can be proven by $prove$ with $proof$ as part of the witness $witness_1$.#footnote[
  This requires that $inputSpace$ is closed under prepending $comm(program)$, so e.g. $inputSpace = union.big_i commitmentSpace^i times inputSpace'$.
]
Since we consider the proof system to be succinct, we expect that $|proof| < |witness|$, and so $|prove(comm(recurse), comm(program), input, witness_1)| < |proof|$,
reducing the proof size (and commonly the verification time required).#footnote[
  This is not guaranteed since it is still possible that $|witness_1| > |witness|$.
  But shrinking proof size often also leads to reducing verification time, which would also reduce the size of the witness.
]
By repeating the approach, this effect can be enhanced further: $|prove(comm(recurse), comm(recurse), comm(program), input, witness_2)| < |prove(comm(recurse), comm(program), input, witness_1)|$.
This general idea of proving the existence of a proof, is known as _proof recursion_.

The recursion approached described above suffers from a drawback however: the instance size grows linearly with the number of recursion layers.
However, the instance has a very regular structure, so instead, one may define $
  verify'(n, comm(recurse'), comm(program), input, proof) = cases(
    verify(comm(program), input, proof) "if" n = 0,
    verify(comm(recurse'), (n - 1, comm(recurse'), comm(program), input), proof) "otherwise"
  ),
$ and $recurse'$ analogously.

= Split recursion

We can combine the two above ideas, proving split programs and recursion, into a split recursion approach.
Practically, we want to introduce a split of $verify$ into $vbin$ and $vfld$, responsible respectively
for checking the binary-oriented parts of the proof (such as hash functions), and dealing with native field arithmetic.
As a first instinct, we would write $vbin(comm(program), input, proof) and vfld(comm(program), input, proof)$.
However, this formulation does not allow for coordination between the two split verifiers.
By allowing some form of "communication" between the split verifiers, we can enable them to use results of (intermediate) computations
of one another, such as having $vbin$ compute a Fiat-Shamir random challenge, which $vfld$ can then use as a random extension field element.
To do this, we introduce the "communication record" $record$, which simultaneously contains the parts of the proof string that are relevant to both sides of the split,
and any value that one part of the split assumes to be correct, as ensured by the other part.

To enable efficient proving of the above split, we choose a probabilistic checksum that with negligible soundness error,
based on randomness provided by the verifier or a non-interactive transform.
In particular, $cksum(x) = chevron.l x, z chevron.r$ for a random zero-evader $z$,
which should not be known to the prover before being bound to both $input$ in some way.
If the proof systems for the split verifier work over different fields, field emulation would need to happen on one side, with the other using native arithmetic,
or both sides could work in a common target field that is simpler to emulate in both.#footnote[
  In a practical implementation with flock and the lambda proof system side by side, an inner product in the goldilocks extension field should
  be possible in a repetitive binary circuit that fits well in flock's model.
]
Choices for the structure of $z$ include $z = (1, alpha, alpha^2, ..., alpha^(lr(|x|) - 1))$ and $z = (alpha_1, alpha_2, alpha_3, ..., alpha_(|x|))$.
The former has a soundness loss linear in the size of $x$, while the latter will require more computational
work to derive independent challenges inside of the verifier.
As a tradeoff, one could consider the mixture of both, through 
$z = (alpha_1, alpha_1^2, ..., alpha_1^ell, alpha_2, alpha_2^2, ..., alpha_(lr(|x|)/ell)^ell)$, with a soundness loss $ell$ but only
$lr(|x|)/ell$ independent challenges to derive.
To avoid having to prove the derivation of the random challenges, they can be made into a public input.#footnote[
  This requires a succinct description of $z$ (e.g. the single value $alpha$), as otherwise the shrinking
  effect of providing $proof$ as private witness is lost.
]
Where needed, multiple independent inner products can be used to amplify soundness.


#rj[Explicit form of the split]
If we then set the input to be $input = proof || record$, and 
#rj[note about shrinking input a bit by restricting what's used in $proof$?]

In an implementation of this approach, the verifier programs --- or short commitments to them ---
would be publicly known and part of the description of the proof system,
whereas a short commitment to the original RISC-V program would be part of a verifying key,
so that a verifier would not need to recompute it for every individual proof of the same program.



== Split base proofs

As an additional application of proving split programs, it is possible to split the proof of the base VM.
In such a case, the communication record could e.g. consist of hash permutation input-output pairs, which the
base VM binds to the program execution, while a second, dedicated proof system takes care of proving the correct
evaluation of the permutation.
In case of different proof systems being more optimal for different hash permutations or other acceleration purposes,
this approach can be replicated multiple times with multiple communication records.
Combining this with the above checksum and having a verifier that checks all involved proof systems and the checksum consistency
then allows to still apply the full split recursion, and obtain accelerated hash verification throughout the entire stack.


#line(length: 100%)
#rj[Previous version still below for reference during the rewrite]
= Proof recursion <proof-recursion>
We define the instance space $instanceSpace := programSpace times inputSpace tilde.equiv {program: witnessSpace to BB}$;
program-input pairs $(program, input) in instanceSpace$ 
are henceforth referred to as _function instances_, or simply _instances_.
Where the individual components of the pair are irrelevant, an instance is 
denoted as $instance in instanceSpace$.

We define the relation $relation subset.eq instanceSpace times witnessSpace$ where $((program, input), witness) in relation$ if $program(input, witness) = 1$.
This relation induces the language $language subset.eq instanceSpace$ of _solvable instances_,
where $instance in language$ if there exists a witness $witness$ for which $(instance, witness)in relation$.

Lastly, we introduce the instance commitment function $c: instanceSpace to commitmentSpace$.
Note that this commitment scheme does not involve randomness; it is a _deterministic_ scheme.
Randomness is typically required to make a commitment _hiding_.
For the purposes of this discussion, we are not concerned with this property, 
as the function will only be used for committing to public information. 
To simplify notation, we henceforth use $commit(instance)$ to represent the commitment $c(instance)$ of $instance$.

We now assume the existence of a _proof system_ $(prove, verify)$ with 
prover $prove: instanceSpace times witnessSpace to proofSpace$ and 
verifier $verify: commitmentSpace times proofSpace to BB$ that is both
_complete_ --- i.e., $verify$ accepts all valid proofs generated by $prove$ --- 
and _sound_ --- i.e., one cannot create an acceptable proof for an unsolvable instance.

Translating this to the purposes of this VM, a prover wishes to convince the verifier 
that for some agreed upon program ($program in programSpace$) and specified public input ($input in inputSpace$),
they know a private input ($witness in witnessSpace$) such that the program terminates successfully 
(i.e., $(program, input) in language$).
To this end, the prover uses $prove(program(input; dot); witness)$ 
to construct some proof $proof in proofSpace$ and sends this to the verifier.
They then use $verify(comm(program(input; dot)), proof)$ to check that the proof is valid, 
convincing them of the prover's claim.

== Recursively proving proof verification
Now observe that the verifier $verify$ is itself a function in 
$verifierSpace := {hat(f): commitmentSpace times proofSpace to BB} subset.eq programSpace$.
This means that we can use $prove$ to prove that the verification of a proof $proof$ 
for a given instance $instance$ succeeds:
$
  &prove(verify(comm(instance), dot); proof) = proof', text("and")
  &verify(comm(verify(comm(instance), dot)), proof') = one.
$
This new proof $proof'$ thus attests to _the existence of a proof $proof$ that 
satisfies the verifier on the given instance $instance$_.

This concept, colloquially known as _proof recursion_, can be applied repeatedly.
The technique is specifically beneficial for _succinct_ proving systems where proof size
typically shrinks (and verification time reduces) as the level of recursion increases.
The technique is mostly useful in settings where the extra time spent by the prover
is outweighed by the time saved by the verifier(s), 
e.g., a computationally constrained verifier, or multiple verifiers.

== Resolving growing instance complexity <growing-instance-complexity>
While recursive proving leads to a decrease in proof size, this is naively traded off
against an increase in instance complexity.
Looking at a depth-two recursive proof,
$
  prove(verify(comm(verify(comm(instance), dot)), dot); proof') = proof'', text("and")
  verify(comm(verify(comm(verify(comm(instance), dot)), dot)), proof'') = one
$
we see that the verifier first has to derive the commitment
$comm(verify(comm(verify(comm(instance), dot)), dot))$
from the given base instance $instance$ before verifying the proof.
This increase in verifier computation is undesirable and should be avoided.

A solution to this, is to leverage the following variation to the verification algorithm:
$
  verify': commitmentSpace^2 times proofSpace: ([comm(x), comm(y)], proof) mapsto
  verify(comm(x), proof) or verify(comm(y([comm(x), comm(y)], dot)), proof),
$
where it is assumed that $comm(y([comm(x), comm(y)], dot)) in commitmentSpace$ can be constructed efficiently from $comm(x), comm(y) in commitmentSpace$.
Now observe that setting $(comm(x), comm(y)) = (commit(instance), commit(verify'))$ yields
$
  verify'([comm(instance), comm(verify')],  proof) 
  = verify(comm(instance), proof) or verify(comm(verify'([comm(instance), comm(verify')], dot)), proof).
$
In words, $verify'([comm(instance), comm(verify')], dot)$ accepts only if $proof$ is either
a) proof of $instance in language$, or
b) proof of _the existence of a (different) proof_ that satisfies $verify'([comm(instance), comm(verify')], dot)$.
We can now recursively expand the expression, yielding
$
  verify'([commit(instance), commit(verify')], proof)
  &= verify(comm(instance), proof) or verify(comm(verify'([comm(instance), comm(verify')], dot)), proof)\
  &= verify(comm(instance), proof) or verify(comm(verify(comm(instance), dot) or verify(comm(verify'([comm(instance), comm(verify')]; dot)), dot)), proof)\
  &= verify(comm(instance), proof) or verify(comm(verify(comm(instance), dot) or verify(comm(verify(comm(instance), dot) or verify(comm(verify'([comm(instance), comm(verify')], dot)), dot)), dot)), proof)\
  &= verify(comm(instance), proof) or verify(comm(verify(comm(instance), dot) or verify(comm(verify(comm(instance), dot) or verify(comm(verify(comm(instance), dot) or verify(comm(verify'([comm(instance), comm(verify')], dot)), dot)), dot)), dot)), proof),\
  &&text(italic("etc."))
$
This shows us that a prover can use $verify'$ to shrink a proof $proof$ attesting 
to $instance in language$ recursively any number of times, such that the ultimate 
verification will still pass; verification is _complete_.
Secondly, note that the size of the verification input 
$(comm(instance), comm(verify'))$ is _constant_ in the depth of the recursion.
In fact, the size of the verification instance is typically fully determined by 
$comm(instance)$, since $comm(verify')$ can often be precomputed.

#aside[Soundness][
  It is important to note that soundness of this construction is not yet proven.
  For example, there may exist proofs that _attest to the existence of itself_ in a finite number of recursion steps.
  Such a proof would be accepted by $verify'$ even if $instance in.not language$.
  In practice, one might be able to prevent this particular problem by including
  a recursion-level counter in the proof.
]

#aside[$comm(verify')$ absorption][
  Note that $commit(verify')$ must be provided to $verify'$ as a _parameter_;
  absorbing it into $verify'$ would imply an object containing a cryptographic 
  commitment of itself at a static location, which is practically impossible.
]

= Split verification <split-verification>

Proof recursion involves executing the verification algorithm _inside_ the VM.
In practice, we find that the set of operations utilized for verification differs vastly from
those typically performed by guest programs.
Specifically, verification primarily involves hashing and (extension) field arithmetic, 
where especially the second is absent in typical guest programs.

Emulating field arithmetic on a binary arithmetic-oriented VM typically
incurs significant computational overhead.
With the aim of avoiding a performance penalty on this front, we show how one 
might split the verification process in two halves,
such that either half can be executed on a VM with an instruction set tailored to its needs,
while maintaining completeness and soundness of the verification.

== Communication
#let product(f, g) = $(#f and #g)$

When executing the two verification-algorithm halves on distinct VMs,
no direct communication between both algorithms is possible,
even if both VMs are proven using the same proof system.
Yet, practice shows that effective algorithm splits requires some form of communication
between both halves: typically one half performs a verification step to a certain
point, after which the other half continues verification starting from this
intermediate state.
Hence, support for communication is desirable.

Briefly zooming out, we observe that for two algorithm halves to jointly
verify a proof, it is paramount that both subprograms are provided identical
input.
Moreover, we note that split verification is used in _recursion_ only:
the verifier verifies the ultimate proof _outside_ the VM, where the monolithic 
verification algorithm can be executed efficiently.
Furthermore, all input provided during recursion is hinted by the prover, which
has access to the full execution trace before proving, including any information
that would ideally be sent between the two verification halves.

To achieve communication between two programs running on different VMs, 
we thus introduce the concept of a prover-hinted _communication record_ $record$ 
provided as input to both subprocesses.
All values that are to be communicated from one part to another, are stated on this record.
For each value on the record, the "sending" half _verifies_ that it is as expected, 
whilst the "receiving" half _assumes_ its correctness and resumes verification under this assumption.
One can now conclude that the proof satisfies the instance
when both algorithm-halves accept the same record for this input.

#aside("Coupling")[
  As observed, both verification halves must be synchronized to correctly verify a proof.
  This implies that some coupling between both halves must exist.
  This design utilizes little coupling in the VM design, instead forcing 
  the guest programs to solve synchronization, as a result introducing the coupling there. 
  
  This no-coupling VM design permits one of the two halves to transition to a 
  different proof system (e.g., moving to Flock 
  #footnote(link(
    "https://eprint.iacr.org/2026/1329", 
    "Flock: Fast Proving for Batch Boolean Computations. src: https://eprint.iacr.org/2026/1329"
  )) 
  to accelerate hash-verification) while incurring as little design overhead as possible.
]

More formally, we define
$(verify_0, verify_1, d_v)$ 
as a valid _split_ of 
verifier $verify in verifierSpace$ if for all $(comm(instance), proof) in commitmentSpace times proofSpace$
it holds that:
$
  &verify(comm(instance), proof) = 1 implies verify_0(comm(instance), [proof, d_v (comm(instance), proof)]) = 1 and verify_1(comm(instance), [proof, d_v (comm(instance), proof)]) = 1,\
  forall r in recordSpace:&verify_0(comm(instance), [proof, r]) = 1 and verify_1(comm(instance), [proof, r]) = 1 implies verify(comm(instance), proof) = 1,\
$
with
$verify_0, verify_1: commitmentSpace times proofSpace times recordSpace to BB$
and $d_v: commitmentSpace times proofSpace to recordSpace$,
where $recordSpace$ denotes the _communication record space_.
Note that one can now express 
$
	verify(comm(instance), proof) 
	= verify_0(comm(instance), [proof, d_verify (comm(instance), proof)]) 
		dot verify_1(comm(instance), [proof, d_verify (comm(instance), proof)]).
$
We introduce the function product $product(f, g)(input, witness) := f(input, witness) dot g(input, witness)$ for $f, g in programSpace$, which allows us to express
$
	prove(verify(comm(instance), dot); proof)
	&= prove(product(verify_0, verify_1)(comm(instance), dot); [proof, record])
	&= proof',
$
with $record := d_verify (comm(instance), proof)$.

Summarizing, we have now expressed recursive verification in terms of a 
split verifier, where the same instance-proof-record triple was provided to 
both verification halves.
The produced proof $proof'$ now attests to $instance in language$ when
$verify(comm(product(verify_0, verify_1)(comm(instance), dot)), proof') = 1$.

= Split proving
To enable recursion with a split verifier, we start by considering that each part of the split may
be proven in a different proof system.
We consider the case for a valid split verifier $(verify_0, verify_1, d_verify)$
with proof functions $prove_0$ and $prove_1$.
Since these proof systems can potentially use different commitments,
we will write $comm(x)$ and $comm2(x)$ for a (deterministic) commitment to $x$
in the $prove_0$ and $prove_1$ scheme respectively.

To then coherently prove the original verifier $verify$, our goal becomes:

1. $verify_0(comm(bb(x)), [proof_0, record_0]) = 1$
2. $verify_1(comm2(bb(x)), [proof_1, record_1]) = 1$
3. $[proof_0, record_0] = [proof_1, record_1]$

The first two statements would follow naturally from proving the evaluation of $verify_(b)$.
To integrate the last statement, we introduce a "checksum" of the witness, which will be checked by both halves of the split:
$ verify'_(b)([x, s], w) = verify_(b)(x, w) dot (serif("cksum")(w) =^? s). $
The choice of checksum function, in turn, can depend on the choice of proof systems.
We briefly present a few trivial instantiations, before bringing the cost down further.

- $serif("cksum")(x) = serif("Hash")(x)$: compute a hash in both halves, at the cost of needing to evaluate a hash in a proof system that is likely not a good fit for that hash.
- $serif("cksum")(x) = comm2(x)$: recompute the commitment $comm2(x)$ as part of $verify^*_0$, and let $verify^*_1$ simply check that the checksum equals the public commitment.

Finally, we consider the instantiation $serif("chsum")(x) = chevron.l x, z chevron.r$ for a random zero-evader $z$.
This could be implemented by having an additional public input provided to $verify'_(b)$, or by having $verify'_(b)$ itself
derive it from the public inputs and context as a Fiat-Shamir challenge.
In either case, $z$ should not be known to the (recursion) prover before being bound to both $[proof_b, record_b]$ pairs used.
If the proof systems for the split verifier work over different fields, field emulation would need to happen on one side, with the other using native arithmetic,
or both sides could work in a common target field that is simpler to emulate in both.#footnote[
  In a practical implementation with flock and the lambda proof system side by side, an inner product in the goldilocks extension field should
  be possible in a repetitive binary circuit that fits well in flock's model.
]
Choices for the structure of $z$ include $z = (1, alpha, alpha^2, ..., alpha^(lr(|x|) - 1))$ and $z = (alpha_1, alpha_2, alpha_3, ..., alpha_(|x|))$.
The former has a soundness loss linear in the size of $x$, while the latter will require more computational
work to derive independent challenges inside of the verifier.
As a tradeoff, one could consider the mixture of both, through 
$z = (alpha_1, alpha_1^2, ..., alpha_1^ell, alpha_2, alpha_2^2, ..., alpha_(lr(|x|)/ell)^ell)$, with a soundness loss $ell$ but only
$lr(|x|)/ell$ independent challenges to derive.
To avoid having to prove the derivation of the random challenges, they can be made into a public input.#footnote[
  This requires a succinct description of $z$ (e.g. the single value $alpha$), as otherwise the shrinking
  effect of providing $proof$ as private witness is lost.
]
Where needed, multiple independent inner products can be used to amplify soundness.
In settings where both $verify'_(b)$ are in the same proof system, with the same commitment scheme, but different representations of the committed data
(e.g. representing $proof$ as a sequence of committed bytes and as a sequence of extension field elements),
one can even use a permutation argument such as in @logup to check equality of the data.

#aside[Minimizing the length of $z$][
  A larger $[proof, record]$ comes at a cost --- whether a cost of soundness or a cost of deriving more independent random $alpha_i$ ---
  and as such should be kept as short as possible.
  Since values that only one $verify'_(b)$ accesses do not influence $verify'_(1-b)$, the checksummed data need only
  be the subsequence of elements of $[proof, record]$ that is accessed by both $verify'_0$ and $verify'_1$.

  An even stronger version of this additionally allows re-ordering of the elements of this subsequence,
  so that one or both of the verifier halves can have a simpler structure or ordering of its checks.
]

Observe that considering the proof
$ proof_sans("rec") = s || prove_0(verify'_0([comm(x), s], dot); [proof, record]) || prove_1(verify'_1([comm2(x), s], dot); [proof, record]) $
still allows us to treat the final output as a single proof, with a well-defined verifier.
As such, it is possible to construct a split verifier for this combined proof system, and enable full split recursion.

= Split recursion
With proof recursion and split verification formalized, we now combine both concepts into a unified system.
To this end, we first introduce the selector function
$
  &Delta_cal(A): cal(A)^2 times BB to cal(A): (x, y, b) mapsto cases(x & text("if") b=0, y & text("if") b=1),
$
which, given a bit $b in BB$ and two elements $x,y$ of some space $cal(A)$, selects 
an element based on the value of $b$.
We can now use this selector to define $verify^*$ as a variation on $verify'$.
With the right choice of proof system and commitment scheme $comm(x)$, $verify'$ and by extension
$verify^*$ can be applied directly to a proof string $pi$ that is either the output of a base proof,
or a recursive proof that is potentially split as in the previous section.

$
  verify^*([comm(x), comm(y)], [proof, b])
  :&= Delta_BB (verify(comm(x), proof), verify(comm(y([comm(x), comm(y)], dot)), proof), b)\
  &= verify(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), proof).
$
Note here that one can reconstruct $verify'$ from $verify^*$ as
$
	sum_(b in BB) verify^*([comm(x), comm(y)], [proof, b])
	&=^((hexa)) or.big_(b in BB) verify^*([comm(x), comm(y)], [proof, b])\
	&= verify(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), 0), proof) or verify(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), 1), proof)\
	&= verify(comm(x), proof) or verify(comm(y([comm(x), comm(y)], dot)), proof)\
	&= verify'(comm(x), comm(y), proof),\
$
where $(hexa)$ holds under the assumption that a single proof $proof$ cannot 
attest to two distinct instances.
This makes the `OR` operation ($or$) effectively equivalent to the `XOR` operation,
which is equivalent to addition in $BB$.
Hence, $verify^*$ and $verify'$ are effectively equivalent, except that $verify^*$
has the proof include a bit $b$ indicating whether it is verifying a base proof or recursion proof.

We now observe that, for a valid split $(verify_0, verify_1, d_verify)$ of $verify$,
$
	verify^*_0([comm(x), comm(y)], [[proof, b], r]) 
	&:= verify_0(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), [proof, r]),\
	verify^*_1([comm(x), comm(y)], [[proof, b], r]) 
	&:= verify_1(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), [proof, r]),\
  d_(verify^*)([comm(x), comm(y)], [proof, b])
  &:= d_verify (Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), proof)
$
jointly form a valid split of $verify^*$, since
$
	verify^*([comm(x), comm(y)], [proof, b])
	&= verify(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), proof)\
	&= product(verify_0, verify_1)(Delta_commitmentSpace (comm(x), comm(y([comm(x), comm(y)], dot)), b), [proof, r])\
	&= product(verify^*_0, verify^*_1)([comm(x), comm(y)], [[proof, b], r]),\
$
when
$r = d_(verify^*) ([comm(x), comm(y)], [proof, b])$.
By selecting $(comm(x), comm(y)) = (comm(instance), comm(product(verify^*_0, verify^*_1)))$, 
we now obtain
$
	product(verify^*_0, verify^*_1)([comm(instance), comm(product(verify^*_0, verify^*_1))], [[proof, b], r])
	&= verify^*([comm(instance), comm(product(verify^*_0, verify^*_1))], [proof, b])\
	&= verify(Delta_commitmentSpace (comm(instance), comm(product(verify^*_0, verify^*_1)([comm(instance),comm(product(verify^*_0, verify^*_1))], dot)), b), proof)\
	&= Delta_BB (verify(comm(instance), proof), verify(comm(product(verify^*_0, verify^*_1)([comm(instance),comm(product(verify^*_0, verify^*_1))], dot)), proof), b)\
	&= verify(comm(instance), proof) dot (1-b) + verify(comm(product(verify^*_0, verify^*_1)([comm(instance),comm(product(verify^*_0, verify^*_1))], dot)), proof) dot b,
$
i.e., a split verification algorithm that checks whether $proof$ attests a) to $instance in language$ when $b=0$ or b) to the existence of a proof that does, when $b=1$.
Importantly, this can be achieved recursively, as
$
	#h(8em) // alignment purposes
	&prove(instance; witness) &&to proof_(0),\
	&prove(product(verify^*_0, verify^*_1)([comm(instance), comm(product(verify^*_0, verify^*_1))], dot); [[proof_(0), 0], r_(0)]) &&to [proof_(1), 1],\
	&prove(product(verify^*_0, verify^*_1)([comm(instance), comm(product(verify^*_0, verify^*_1))], dot); [[proof_(1), 1], r_(1)]) &&to [proof_(2), 1],\
	&prove(product(verify^*_0, verify^*_1)([comm(instance), comm(product(verify^*_0, verify^*_1))], dot); [[proof_(2), 1], r_(2)]) &&to [proof_(3), 1],
  &&#h(8em)text(italic("etc."))
$
with
$r_i := d_(verify^*)([comm(instance), comm(product(verify^*_0, verify^*_1))], [proof_i, 1-delta_(i,0)])$,
where $delta_(i,j)$ denotes the Kronecker delta function.

= The theory applied

We now discuss how the split-recursion system is integrated in practice.

== The split
Let $v$ denote the verification algorithm performing all steps outlined in @verification.
We split $v$ into halves $vfld$ and $vbin$ such that an efficient
arithmetization is achieved when the former is executed in the _field-VM_ (@field-VM)
and the latter on the _RiscV-VM_ (@cpu).
Practically speaking, $vfld$ is put in charge of all verification steps
involving _field_ arithmetic --- e.g., verifying `FRI` folding --- 
while $vbin$ performs all _binary_ arithmetic --- e.g., challenge derivation
by means of the Fiat-Shamir transformation.

The communication record primarily consists of the various Fiat-Shamir-derived
challenges required by $vfld$ to complete verification.
During execution, $vbin$ is in charge of validating these record values,
while $vfld$ assumes them to be correct.

#et([update the communication record overview once @verification is complete.])

== Recursive instance verification
In @growing-instance-complexity, it is assumed that one can efficiently construct
the commitment $comm(y([comm(x), comm(y)], dot))$ from $(comm(x), comm(y))$.
We show that this assumption holds in practice.

First, note that for an instance $program(input, dot)$, the program 
$program$ and input $input$ are committed to separately.
Recall that a (split) program is encoded as one or more 
`DECODE` (@decode) and/or `FIELD-DECODE` (@field-decode) tables, while the 
input $input$ --- and private input $witness$ and record $record$ for that matter 
--- are made available to the VMs by means of `PAGE` tables (@streaming:chip:page).
In this proof system, the prover commits to each of these tables individually
by means of sharing _the root of their merkle-tree_.
#footnote([
  To clarify the process: 
  + every table column is _interpolated_, creating a polynomial that 
    evaluates to the column entries on specific inputs,
  + the polynomial is _encoded_, creating a codeword of polynomial evaluations 
    over a different, larger domain,
  + the codewords are _batched_, turning a list of codewords into a codeword of lists, and
  + the batched codeword is _merkle-committed_, yielding the tree root.
])

In practice, the bytes of the instance and proof are provided in `PAGE` tables in
an order that speeds up processing.
This ordering often puts values to be committed scattered across several tables.
A guest program can condense this representation, by writing the values to be
committed to `stdout`, which must be backed by `PAGE` tables that store the written
bytes in the order they are written.
These `PAGE` tables can then be provided to the verifier, who uses it as part of
verifying the proof.
Note that it is not a problem that comitting in this way is at the discretion of the VM's
guest program: in recursive verification, the guest program is publically known.

Hence, by having $vbin ([comm(x), comm(y)], [[proof, b], record])$ write
the commitments $comm(x)$ and $comm(y)$ it is provided to `stdout`, and using 
the same commitments to check the proof's `PAGE` tables for the commitment 
domain (see @memory) when $b=1$, the ultimate verifier of the
final proof can be confident that the same verification algorithm was used
at every recursion step when verifying 
$(comm(x), comm(y)) = (comm(instance), comm(product(vbin, vfld)))$.

== Summary

*Communication record $record$:*\
The communication record contains all challenges derived from the proof by
means of the Fiat-Shamir transformation.

*`RiscV-VM` subalgorithm*
$vbin ([comm(instance), comm(instance2)], [[proof, b], record])$:
- `write` $comm(instance)$ and $comm(instance2)$ to `stdout`.
- derives challenges from $proof$ by means of Fiat-Shamir, and assert that they 
  match those located in $record$ at the expected location.
- Performs the binary arithmetic steps required to verify that $proof$ attests
  to $instance$ (when $b=0$) or $instance2$ (when $b = 1$),
  given the derived challenges.
  - Importantly, when $b = 1$, assert that the proof's openings of the `PAGE` 
    tables backing the commitment domain include $comm(instance)$ and 
    $comm(instance2)$ at the expected location.

*`Field-VM` subalgorithm*
$vfld ([comm(instance), comm(instance2)], [[proof, b], record])$:
- assert that $b in {0, 1}$
- Performs the field arithmetic steps required to verify that $proof$ attests
  to $instance$ (when $b=0$) or $instance2$ (when $b = 1$),
  given the challenges stated on the $record$.
