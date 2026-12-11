/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.Loewner
import Mathlib.Tactic

/-!
# Pullback and Bandwidth Re-Parametrisation (Proposition 5.1)

Formalizes `prop:pullback`:
1. `U_Φ(x | S) = U_static(π(x, S))` and `K_adap((x, S), (x', S')) = K_static(π(x, S), π(x', S'))`,
   where `π(x, S) = S⁻¹ x` is surjective, inducing an isometric pullback `f ↦ f ∘ π`.
2. Uniform input scaling `K_{α, β}(r x, r x') = K_{r α, r² β}(x, x')`.
-/

public section

namespace IQPScaleExpansion

/-- Positive diagonal scale matrices `S = diag(σ_1, ..., σ_n)` with `σ_j > 0`. -/
@[expose] def ScaleVec (n : ℕ) : Type :=
  {σ : Fin n → ℝ // ∀ j : Fin n, 0 < σ j}

/-- Standardisation map `π(x, S) = S⁻¹ x`. -/
@[expose] noncomputable def standardize {n : ℕ} (x : Fin n → ℝ) (S : ScaleVec n) : Fin n → ℝ :=
  fun j => x j / S.1 j

/-- Static IQP circuit phase `θ_z(u)` with general couplings `α_j` and `β_{jk}`. -/
@[expose] noncomputable def iqpPhase {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ) (u : Fin n → ℝ) (z : Fin n → Bool) : ℝ :=
  ∑ j : Fin n, α j * u j * (spinVal (z j) : ℝ) +
  ∑ j : Fin n, ∑ k ∈ Finset.univ.filter (fun k : Fin n => j < k),
    β j k * (u j * u k) * ((spinVal (z j) : ℝ) * (spinVal (z k) : ℝ))

/-- Adaptive IQP circuit phase `θ_z(x | S)` with scale-conditioned gates. -/
@[expose] noncomputable def adapPhase {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (x : Fin n → ℝ) (S : ScaleVec n) (z : Fin n → Bool) : ℝ :=
  ∑ j : Fin n, α j * (x j / S.1 j) * (spinVal (z j) : ℝ) +
  ∑ j : Fin n, ∑ k ∈ Finset.univ.filter (fun k : Fin n => j < k),
    β j k * ((x j / S.1 j) * (x k / S.1 k)) * ((spinVal (z j) : ℝ) * (spinVal (z k) : ℝ))

/-- Static fidelity IQP kernel `K_static(u, u')`. -/
@[expose] noncomputable def iqpKernel {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ) (u u' : Fin n → ℝ) : ℝ :=
  (1 / (4 : ℝ) ^ n) *
    ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
      Real.cos ((iqpPhase α β u z - iqpPhase α β u' z) -
        (iqpPhase α β u w - iqpPhase α β u' w))

/-- Adaptive fidelity IQP kernel `K_adap((x, S), (x', S'))`. -/
@[expose] noncomputable def adapKernel {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (p p' : (Fin n → ℝ) × ScaleVec n) : ℝ :=
  (1 / (4 : ℝ) ^ n) *
    ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
      Real.cos ((adapPhase α β p.1 p.2 z - adapPhase α β p'.1 p'.2 z) -
        (adapPhase α β p.1 p.2 w - adapPhase α β p'.1 p'.2 w))

/-- Proposition 5.1(1a): Gate-phase factorisation `θ_z(x | S) = θ_z(π(x, S))`. -/
theorem adapPhase_eq_iqpPhase {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (x : Fin n → ℝ) (S : ScaleVec n) (z : Fin n → Bool) :
    adapPhase α β x S z = iqpPhase α β (standardize x S) z :=
  rfl

/-- Proposition 5.1(1b): Kernel pullback
`K_adap((x, S), (x', S')) = K_static(π(x, S), π(x', S'))`. -/
theorem adapKernel_eq_iqpKernel {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (x x' : Fin n → ℝ) (S S' : ScaleVec n) :
    adapKernel α β (x, S) (x', S') = iqpKernel α β (standardize x S) (standardize x' S') :=
  rfl

/-- Proposition 5.1(1c): Surjectivity of `π : ℝ^n × 𝒮 → ℝ^n`. -/
theorem standardize_surjective (n : ℕ) :
    Function.Surjective (fun p : (Fin n → ℝ) × ScaleVec n => standardize p.1 p.2) := by
  intro u
  refine ⟨(u, ⟨fun _ => 1, fun _ => zero_lt_one⟩), ?_⟩
  funext j
  simp [standardize]

/-- Proposition 5.1(1d): Injectivity of the pullback map `f ↦ f ∘ π`. -/
theorem pullback_injective {n : ℕ} {f g : (Fin n → ℝ) → ℝ}
    (h : ∀ (x : Fin n → ℝ) (S : ScaleVec n), f (standardize x S) = g (standardize x S)) :
    f = g := by
  funext u
  rcases standardize_surjective n u with ⟨⟨x, S⟩, rfl⟩
  exact h x S

/-- Proposition 5.1(1e): Isometry of RKHS quadratic forms under pullback `π`. -/
theorem pullback_rkhs_isometry {n N : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (a : Fin N → ℝ) (x : Fin N → Fin n → ℝ) (S : Fin N → ScaleVec n) :
    quadForm (fun i j => adapKernel α β (x i, S i) (x j, S j)) a =
      quadForm (fun i j => iqpKernel α β (standardize (x i) (S i)) (standardize (x j) (S j))) a :=
  rfl

/-- Phase identity for uniform input scaling `r`. -/
lemma iqpPhase_smul {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (r : ℝ) (x : Fin n → ℝ) (z : Fin n → Bool) :
    iqpPhase α β (fun j => r * x j) z =
      iqpPhase (fun j => r * α j) (fun j k => r ^ 2 * β j k) x z := by
  unfold iqpPhase
  congr 1
  · refine Finset.sum_congr rfl fun j _ => by ring
  · refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun k _ => by ring

/-- Proposition 5.1(2): Bandwidth re-parametrisation
`K_{α, β}(r x, r x') = K_{r α, r² β}(x, x')`. -/
theorem iqpKernel_smul {n : ℕ}
    (α : Fin n → ℝ) (β : Fin n → Fin n → ℝ)
    (r : ℝ) (x x' : Fin n → ℝ) :
    iqpKernel α β (fun j => r * x j) (fun j => r * x' j) =
      iqpKernel (fun j => r * α j) (fun j k => r ^ 2 * β j k) x x' := by
  unfold iqpKernel
  congr 1
  refine Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun w _ => ?_
  simp only [iqpPhase_smul]

end IQPScaleExpansion
