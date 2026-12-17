module

public import LambdaVM.Field
public import Clean.Gadgets.Boolean

@[expose] public section

/-!
# IS_BIT (spec/src/is_bit.toml)

Constraint template: when `cond ≠ 0`, `X` must lie in `{0, 1}`.
Single constraint: `cond · X · (1 − X) = 0`. Chips use the unconditional form `isBit`
on their flags, and BRANCH the guarded `isBitIf`; `IsBit.circuit` is `isBitIf` with its meaning
proven.
-/

namespace LambdaVM

/-- `IS_BIT<1, X>`: `x` is a bit. -/
@[circuit_norm]
def isBit (x : Expression (F p)) : Circuit (F p) Unit :=
  assertZero (x * (1 - x))

-- Circuit inference does not unfold user wrappers; bridge it to its body.
instance (x : Expression (F p)) : ExplicitCircuit (isBit x) :=
  .of_eq (circuit' := assertZero (x * (1 - x))) rfl (by infer_explicit_circuit)

/-- `IS_BIT<cond, X>`: `x` is a bit whenever `cond ≠ 0`, and nothing otherwise.

The guarded form the spec writes as `cond => IS_BIT<X>`, kept as one degree-3 constraint
rather than a branch in the `Circuit`, because that is how the prover emits it. BRANCH is the
first chip here to need it: it writes the same addition twice, once per base, and only the one
`JALR` selects is active. -/
@[circuit_norm]
def isBitIf (cond x : Expression (F p)) : Circuit (F p) Unit :=
  assertZero (cond * x * (1 - x))

instance (cond x : Expression (F p)) : ExplicitCircuit (isBitIf cond x) :=
  .of_eq (circuit' := assertZero (cond * x * (1 - x))) rfl (by infer_explicit_circuit)

namespace IsBit

structure Inputs (F : Type) where
  cond : F
  x : F
deriving ProvableStruct

/-- The template is `isBitIf`, with its inputs bundled. -/
def main (inputs : Var Inputs (F p)) : Circuit (F p) Unit :=
  isBitIf inputs.cond inputs.x

instance (inputs : Var Inputs (F p)) : ExplicitCircuit (main inputs) :=
  inferInstanceAs (ExplicitCircuit (isBitIf inputs.cond inputs.x))

def circuit : FormalAssertion (F p) Inputs where
  main

  Spec := fun { cond, x } => cond ≠ 0 → IsBool x

  soundness := by
    circuit_proof_start
    intro h_cond
    rw [mul_assoc, mul_eq_zero] at h_holds
    exact mul_one_sub_eq_zero_iff.mp (h_holds.resolve_left h_cond)

  completeness := by
    circuit_proof_start
    by_cases h_cond : input_cond = 0
    · simp [h_cond]
    · rw [mul_assoc, mul_one_sub_eq_zero_iff.mpr (h_spec h_cond), mul_zero]

end IsBit

end LambdaVM
