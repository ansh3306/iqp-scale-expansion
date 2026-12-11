/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# RKHS Membership and Exact Norm Calculations (Lemma 2.1)

Formalizes the algebraic obstruction to membership of the misspecified target `g_0`
in the IQP RKHS `ℋ_K` and the exact RKHS norm squared of the well-specified target `g_0^{rkhs}`.
-/

public section

namespace IQPScaleExpansion

/-- Spin value `±1` encoded as `Bool`. -/
@[expose] def spinVal (b : Bool) : ℤ := if b then 1 else -1

/-- Linear phase difference `ξ_{z,w}` (up to factor `α`). -/
@[expose] def xi {n : ℕ} (z w : Fin n → Bool) (j : Fin n) : ℤ :=
  spinVal (z j) - spinVal (w j)

/-- Quadratic phase difference `A_{z,w}` on the path graph (up to factor `β/2`). -/
@[expose] def quadA {n : ℕ} (z w : Fin n → Bool) (i j : Fin n) : ℤ :=
  if i.val + 1 = j.val ∨ j.val + 1 = i.val then
    spinVal (z i) * spinVal (z j) - spinVal (w i) * spinVal (w j)
  else 0

lemma spinVal_eq_iff (a b : Bool) : spinVal a = spinVal b ↔ a = b := by
  cases a <;> cases b <;> decide

lemma xi_eq_zero_iff {n : ℕ} (z w : Fin n → Bool) (k : Fin n) :
    xi z w k = 0 ↔ z k = w k := by
  simp only [xi, sub_eq_zero, spinVal_eq_iff]

lemma xi_eq_two_iff {n : ℕ} (z w : Fin n → Bool) (k : Fin n) :
    xi z w k = 2 ↔ z k = true ∧ w k = false := by
  unfold xi spinVal
  cases z k <;> cases w k <;> decide

/-- Lemma 2.1(1a): For `n ≥ 2`, no pair `(z, w)` produces a pure linear phase `2α u_j`. -/
theorem no_pure_linear_phase {n : ℕ} (hn : 2 ≤ n) (j : Fin n) (z w : Fin n → Bool)
    (hxi : ∀ k, xi z w k = if k = j then 2 else 0)
    (hA : ∀ i k, quadA z w i k = 0) : False := by
  have hj : z j = true ∧ w j = false := by
    have := hxi j
    simp only [↓reduceIte] at this
    exact (xi_eq_two_iff z w j).mp this
  obtain ⟨k, hkj, hadj⟩ : ∃ k : Fin n, k ≠ j ∧ (j.val + 1 = k.val ∨ k.val + 1 = j.val) := by
    by_cases h : j.val + 1 < n
    · refine ⟨⟨j.val + 1, h⟩, ?_, Or.inl rfl⟩
      intro heq
      have hval : j.val + 1 = j.val := congrArg Fin.val heq
      omega
    · have hjpos : 0 < j.val := by omega
      refine ⟨⟨j.val - 1, by omega⟩, ?_, Or.inr (by dsimp; omega)⟩
      intro heq
      have hval : j.val - 1 = j.val := congrArg Fin.val heq
      omega
  have hk_eq : z k = w k := by
    have := hxi k
    simp only [hkj, ↓reduceIte] at this
    exact (xi_eq_zero_iff z w k).mp this
  have hAjk := hA j k
  unfold quadA at hAjk
  simp only [hadj, ↓reduceIte, hj.1, hj.2, hk_eq] at hAjk
  unfold spinVal at hAjk
  cases hwk : w k <;>
    simp [hwk] at hAjk

/-- Lemma 2.1(1b): No pair `(z, w)` produces a pure quadratic phase (`ξ = 0`, `A ≠ 0`). -/
theorem no_pure_quadratic_phase {n : ℕ} (z w : Fin n → Bool)
    (hxi : ∀ k, xi z w k = 0) (i j : Fin n) : quadA z w i j = 0 := by
  have hi : z i = w i := (xi_eq_zero_iff z w i).mp (hxi i)
  have hj : z j = w j := (xi_eq_zero_iff z w j).mp (hxi j)
  unfold quadA
  simp [hi, hj]

/-- Lemma 2.1(2): Exact RKHS norm squared of `g_0^{rkhs}` for `n ≥ 2`. -/
theorem rkhs_norm_sq (n : ℕ) (hn : 2 ≤ n) :
    ((1 : ℝ) / n) *
      (2 * ((4 : ℝ) ^ n / (2 : ℝ) ^ (n - 1)) +
        ((n : ℝ) - 2) * ((4 : ℝ) ^ n / (2 : ℝ) ^ (n - 2))) =
    (2 : ℝ) ^ (n + 2) * ((n : ℝ) - 1) / n := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (by omega : n ≠ 0)
  have h4 : (4 : ℝ) ^ n = (2 : ℝ) ^ (2 * n) := by
    rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, ← pow_mul]
  have h1 : (4 : ℝ) ^ n / (2 : ℝ) ^ (n - 1) = (2 : ℝ) ^ (n + 1) := by
    rw [h4, div_eq_iff (pow_ne_zero _ (by norm_num : (2 : ℝ) ≠ 0)), ← pow_add]
    congr 1; omega
  have h2 : (4 : ℝ) ^ n / (2 : ℝ) ^ (n - 2) = (2 : ℝ) ^ (n + 2) := by
    rw [h4, div_eq_iff (pow_ne_zero _ (by norm_num : (2 : ℝ) ≠ 0)), ← pow_add]
    congr 1; omega
  rw [h1, h2]
  have hpow : (2 : ℝ) ^ (n + 2) = 2 * (2 : ℝ) ^ (n + 1) := by
    rw [show n + 2 = (n + 1) + 1 by omega, pow_succ, mul_comm]
  rw [hpow]
  field_simp [hn0]
  ring

/-- Lemma 2.1(2) specialization at `n = 8`. -/
theorem rkhs_norm_sq_eight :
    (2 : ℝ) ^ (8 + 2) * ((8 : ℝ) - 1) / 8 = 896 := by
  norm_num

end IQPScaleExpansion
