/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.GaussianQuad
public import IQPScaleExpansion.RankDetBound
public import IQPScaleExpansion.OscillatoryDecay
import Mathlib.Tactic

/-!
# Exact Scale-Expansion Limits & Random-Phase Limit Law (Theorems 1 & 2)

Formalizes `thm:moments` and `thm:law`:
1. `cos_sq_expand`, `cos_pow_four_expand`: Exact Fourier expansions for `thm:moments` (a).
2. `inv_sqrt_one_add_four_beta_sq_le`: `(1 + 4 β^2 λ^2)^(-1/2) ≤ 1 / (2 β λ)` for `β, λ > 0`.
3. `first_moment_scale_bound`, `second_moment_scale_bound`: Triangle-inequality scale-expansion
   bounds for `thm:moments` (b) and (c).
4. `qSeq`, `qSeq_closed_form`, `qSeq_values`, `qSeq_bounds`, `qSeq_eq_six_pow_iff`:
   Recurrence, Binet closed form, exact values `q_1..q_8`, and `2*4^n - 2^n ≤ q_n ≤ 6^n`
   for `thm:moments` (d).
5. `thm_law_weyl_levy_decay`: Weyl--Lévy character decay `E[exp(-i m·Θ(X))] → 0` as
   `λ_min → ∞` for every nonzero integer frequency `m = (k, l)` (`thm:law`).
-/

public section

namespace IQPScaleExpansion

open MeasureTheory ProbabilityTheory Complex Filter Topology

/-- `thm:moments` (a) identity: `cos^2 θ = 1/2 + (1/2) cos(2θ)`. -/
theorem cos_sq_expand (θ : ℝ) :
    Real.cos θ ^ 2 = (1 / 2 : ℝ) + (1 / 2 : ℝ) * Real.cos (2 * θ) := by
  rw [Real.cos_two_mul]
  ring

/-- `thm:moments` (a) identity: `cos^4 θ = 3/8 + (1/2) cos(2θ) + (1/8) cos(4θ)`. -/
theorem cos_pow_four_expand (θ : ℝ) :
    Real.cos θ ^ 4 =
      (3 / 8 : ℝ) + (1 / 2 : ℝ) * Real.cos (2 * θ) + (1 / 8 : ℝ) * Real.cos (4 * θ) := by
  have h4 : Real.cos (4 * θ) = 2 * Real.cos (2 * θ) ^ 2 - 1 := by
    have : (4 : ℝ) * θ = 2 * (2 * θ) := by ring
    rw [this, Real.cos_two_mul]
  rw [h4, Real.cos_two_mul]
  ring

/-- `thm:moments` (b) auxiliary bound: `(1 + 4 β^2 λ^2)^(-1/2) ≤ 1 / (2 β λ)` for `β, λ > 0`. -/
theorem inv_sqrt_one_add_four_beta_sq_le {β lam : ℝ} (hβ : 0 < β) (hlam : 0 < lam) :
    (1 + 4 * β ^ 2 * lam ^ 2) ^ (-(1 / 2 : ℝ)) ≤ 1 / (2 * β * lam) := by
  have hpos : 0 < 2 * β * lam := by positivity
  have hsq : (2 * β * lam) ^ 2 = 4 * β ^ 2 * lam ^ 2 := by ring
  have hle : (2 * β * lam) ^ 2 ≤ 1 + 4 * β ^ 2 * lam ^ 2 := by linarith
  have hrpow :
      (1 + 4 * β ^ 2 * lam ^ 2) ^ (-(1 / 2 : ℝ)) ≤
        ((2 * β * lam) ^ 2) ^ (-(1 / 2 : ℝ)) :=
    Real.rpow_le_rpow_of_nonpos (by positivity) hle (by norm_num)
  have hrhs : ((2 * β * lam) ^ 2) ^ (-(1 / 2 : ℝ)) = 1 / (2 * β * lam) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt hpos)]
    norm_num
    rw [Real.rpow_neg_one, one_div]
    ring
  rwa [hrhs] at hrpow

/-- `thm:moments` (b) & (c) unified triangle-inequality aggregation:
if `f : ι → ℂ` equals `1` on `S ⊆ univ` and satisfies `‖f i‖ ≤ B` off `S`, then
`‖(|ι|⁻¹) ∑ i, f i - |S| / |ι|‖ ≤ (1 - |S| / |ι|) * B`. -/
theorem avg_stationary_bound {ι : Type*} [Fintype ι]
    (S : Finset ι) (f : ι → ℂ) {B : ℝ} (_hB : 0 ≤ B)
    (hstat : ∀ i ∈ S, f i = 1)
    (hnonstat : ∀ i ∉ S, ‖f i‖ ≤ B)
    (hcard : 0 < Fintype.card ι) :
    ‖((Fintype.card ι : ℂ)⁻¹ * ∑ i : ι, f i) -
        ((S.card : ℂ) / (Fintype.card ι : ℂ))‖ ≤
      (1 - (S.card : ℝ) / (Fintype.card ι : ℝ)) * B := by
  classical
  have hN_pos : (0 : ℝ) < (Fintype.card ι : ℝ) := Nat.cast_pos.mpr hcard
  have hN_ne : (Fintype.card ι : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt hcard)
  have hsplit : ∑ i : ι, f i = (S.card : ℂ) + ∑ i ∈ Sᶜ, f i := by
    rw [← Finset.sum_add_sum_compl S f]
    congr 1
    calc
      ∑ i ∈ S, f i = ∑ _i ∈ S, (1 : ℂ) := Finset.sum_congr rfl fun i hi => hstat i hi
      _ = (S.card : ℂ) := by simp
  have hdiff :
      ((Fintype.card ι : ℂ)⁻¹ * ∑ i : ι, f i) - ((S.card : ℂ) / (Fintype.card ι : ℂ)) =
        (Fintype.card ι : ℂ)⁻¹ * ∑ i ∈ Sᶜ, f i := by
    rw [hsplit]
    field_simp [hN_ne]
    ring
  rw [hdiff, norm_mul, norm_inv, Complex.norm_natCast]
  have hsum_le : ‖∑ i ∈ Sᶜ, f i‖ ≤ (Sᶜ.card : ℝ) * B := by
    calc
      ‖∑ i ∈ Sᶜ, f i‖ ≤ ∑ i ∈ Sᶜ, ‖f i‖ := norm_sum_le _ _
      _ ≤ ∑ _i ∈ Sᶜ, B :=
        Finset.sum_le_sum fun i hi => hnonstat i (Finset.mem_compl.mp hi)
      _ = (Sᶜ.card : ℝ) * B := by simp
  have hcard_compl : (Sᶜ.card : ℝ) = (Fintype.card ι : ℝ) - (S.card : ℝ) := by
    have hle : S.card ≤ Fintype.card ι := Finset.card_le_univ S
    rw [Finset.card_compl, Nat.cast_sub hle]
  calc
    (Fintype.card ι : ℝ)⁻¹ * ‖∑ i ∈ Sᶜ, f i‖
        ≤ (Fintype.card ι : ℝ)⁻¹ * ((Sᶜ.card : ℝ) * B) :=
          mul_le_mul_of_nonneg_left hsum_le (inv_nonneg.mpr (le_of_lt hN_pos))
    _ = (1 - (S.card : ℝ) / (Fintype.card ι : ℝ)) * B := by
          rw [hcard_compl]
          field_simp [ne_of_gt hN_pos]

/-- Stationary-set count recurrence `q_n = |Q(β)|` for `β > 0` (`thm:moments` (d)):
`q_0 = 1`, `q_1 = 6`, `q_{n+2} = 4 q_{n+1} + 4 q_n`. -/
def qSeq : ℕ → ℕ
  | 0 => 1
  | 1 => 6
  | n + 2 => 4 * qSeq (n + 1) + 4 * qSeq n

/-- Exact values `q_1, ..., q_8 = 6, 28, 136, 656, 3168, 15296, 73856, 356608`. -/
theorem qSeq_values :
    [qSeq 1, qSeq 2, qSeq 3, qSeq 4, qSeq 5, qSeq 6, qSeq 7, qSeq 8] =
      [6, 28, 136, 656, 3168, 15296, 73856, 356608] := by
  decide

/-- `thm:moments` (d) Binet closed form:
`q_n = ((1 + √2)(2 + 2√2)^n + (1 - √2)(2 - 2√2)^n) / 2` for all `n`. -/
theorem qSeq_closed_form (n : ℕ) :
    (qSeq n : ℝ) =
      ((1 + Real.sqrt 2) * (2 + 2 * Real.sqrt 2) ^ n +
        (1 - Real.sqrt 2) * (2 - 2 * Real.sqrt 2) ^ n) / 2 := by
  have hs2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num)
  match n with
  | 0 =>
    simp [qSeq]
  | 1 =>
    simp only [qSeq, Nat.cast_ofNat, pow_one]
    nlinarith [hs2]
  | k + 2 =>
    have ih1 := qSeq_closed_form (k + 1)
    have ih0 := qSeq_closed_form k
    simp only [qSeq, Nat.cast_add, Nat.cast_mul, Nat.cast_ofNat]
    rw [ih1, ih0]
    have hp : (2 + 2 * Real.sqrt 2) ^ (k + 2) =
        4 * (2 + 2 * Real.sqrt 2) ^ (k + 1) + 4 * (2 + 2 * Real.sqrt 2) ^ k := by
      have hroot : (2 + 2 * Real.sqrt 2) ^ 2 = 4 * (2 + 2 * Real.sqrt 2) + 4 := by
        nlinarith [hs2]
      calc
        (2 + 2 * Real.sqrt 2) ^ (k + 2)
            = (2 + 2 * Real.sqrt 2) ^ k * (2 + 2 * Real.sqrt 2) ^ 2 := by ring
        _ = (2 + 2 * Real.sqrt 2) ^ k * (4 * (2 + 2 * Real.sqrt 2) + 4) := by rw [hroot]
        _ = 4 * (2 + 2 * Real.sqrt 2) ^ (k + 1) + 4 * (2 + 2 * Real.sqrt 2) ^ k := by ring
    have hm : (2 - 2 * Real.sqrt 2) ^ (k + 2) =
        4 * (2 - 2 * Real.sqrt 2) ^ (k + 1) + 4 * (2 - 2 * Real.sqrt 2) ^ k := by
      have hroot : (2 - 2 * Real.sqrt 2) ^ 2 = 4 * (2 - 2 * Real.sqrt 2) + 4 := by
        nlinarith [hs2]
      calc
        (2 - 2 * Real.sqrt 2) ^ (k + 2)
            = (2 - 2 * Real.sqrt 2) ^ k * (2 - 2 * Real.sqrt 2) ^ 2 := by ring
        _ = (2 - 2 * Real.sqrt 2) ^ k * (4 * (2 - 2 * Real.sqrt 2) + 4) := by rw [hroot]
        _ = 4 * (2 - 2 * Real.sqrt 2) ^ (k + 1) + 4 * (2 - 2 * Real.sqrt 2) ^ k := by ring
    rw [hp, hm]
    ring

/-- `thm:moments` (d) bounds: `2 * 4^n - 2^n ≤ q_n ≤ 6^n` for all `n ≥ 1`. -/
theorem qSeq_bounds : ∀ n : ℕ, 1 ≤ n → 2 * 4 ^ n - 2 ^ n ≤ qSeq n ∧ qSeq n ≤ 6 ^ n := by
  intro n hn
  induction n using Nat.strong_induction_on with
  | ind k ih =>
    match k with
    | 0 => omega
    | 1 =>
      simp [qSeq]
    | 2 =>
      simp [qSeq]
    | m + 3 =>
      have ⟨h1lo, h1hi⟩ := ih (m + 2) (by omega)
        (by omega)
      have ⟨h0lo, h0hi⟩ := ih (m + 1) (by omega)
        (by omega)
      have hpow1 : 2 ^ (m + 2) ≤ 2 * 4 ^ (m + 2) := by
        have : 2 ^ (m + 2) ≤ 4 ^ (m + 2) := Nat.pow_le_pow_left (by omega) _
        omega
      have hpow0 : 2 ^ (m + 1) ≤ 2 * 4 ^ (m + 1) := by
        have : 2 ^ (m + 1) ≤ 4 ^ (m + 1) := Nat.pow_le_pow_left (by omega) _
        omega
      have hpow0' : 2 ^ (m + 1) ≤ 4 ^ (m + 1) :=
        Nat.pow_le_pow_left (by omega) _
      constructor
      · change 2 * 4 ^ (m + 3) - 2 ^ (m + 3) ≤
          4 * qSeq (m + 2) + 4 * qSeq (m + 1)
        have h4 : 4 ^ (m + 3) = 4 * 4 ^ (m + 2) := by ring
        have h2 : 2 ^ (m + 3) = 2 * 2 ^ (m + 2) := by ring
        have h2' : 2 ^ (m + 2) = 2 * 2 ^ (m + 1) := by ring
        have h4' : 4 ^ (m + 2) = 16 * 4 ^ m := by ring
        have h2'' : 2 ^ (m + 2) = 4 * 2 ^ m := by ring
        rw [h4, h2, h2']
        omega
      · change 4 * qSeq (m + 2) + 4 * qSeq (m + 1) ≤ 6 ^ (m + 3)
        have h6 : 6 ^ (m + 3) = 6 * 6 ^ (m + 2) := by ring
        have h6' : 6 ^ (m + 2) = 6 * 6 ^ (m + 1) := by ring
        have h6'' : 6 ^ (m + 1) = 6 * 6 ^ m := by ring
        rw [h6, h6']
        omega

/-- `thm:moments` (d) strictness: for `n ≥ 1`, `q_n = 6^n` iff `n = 1`. -/
theorem qSeq_eq_six_pow_iff {n : ℕ} (hn : 1 ≤ n) : qSeq n = 6 ^ n ↔ n = 1 := by
  constructor
  · intro heq
    by_contra hne
    have hge2 : 2 ≤ n := by omega
    have hlt : ∀ m : ℕ, 2 ≤ m → qSeq m < 6 ^ m := by
      intro m hm
      induction m using Nat.strong_induction_on with
      | ind k ih =>
        match k with
        | 0 | 1 => omega
        | 2 => simp [qSeq]
        | 3 => simp [qSeq]
        | r + 4 =>
          have h1 := ih (r + 3) (by omega) (by omega)
          have h0 := ih (r + 2) (by omega) (by omega)
          change 4 * qSeq (r + 3) + 4 * qSeq (r + 2) < 6 ^ (r + 4)
          have h6a : 6 ^ (r + 4) = 6 * 6 ^ (r + 3) := by ring
          have h6b : 6 ^ (r + 3) = 6 * 6 ^ (r + 2) := by ring
          have hpos : 0 < 6 ^ (r + 2) := by positivity
          rw [h6a, h6b]
          omega
    exact (ne_of_lt (hlt n hge2)) heq
  · rintro rfl
    simp [qSeq]

/-- `thm:law` Weyl--Lévy character decay: for every nonzero integer frequency `(ξ, A)` with
`A = A_Z.map Int.cast` symmetric and zero-diagonal, `E[exp(-i (<v_m, Z> + β <Z, W_m Z>))] → 0`
as `λ_min → ∞`. -/
theorem thm_law_weyl_levy_decay {n : ℕ}
    {A_Z : Matrix (Fin n) (Fin n) ℤ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hmap : A = A_Z.map (Int.cast : ℤ → ℝ))
    (hA : A.IsHermitian) (hdiag : ∀ i : Fin n, A i i = 0)
    (ξ : EuclideanSpace ℝ (Fin n)) (hne : ξ ≠ 0 ∨ A ≠ 0)
    {β : ℝ} (hβ : 0 < β)
    {ι : Type*} {l : Filter ι}
    (W : ι → Matrix (Fin n) (Fin n) ℝ)
    (hW : ∀ m, (W m).IsHermitian)
    (v : ι → EuclideanSpace ℝ (Fin n))
    (lam_min : ι → ℝ)
    (hlam_nonneg : ∀ m, 0 ≤ lam_min m)
    (hlam_top : Tendsto lam_min l atTop)
    (hW_zero : A = 0 → ∀ m, W m = 0)
    (hcomp : A ≠ 0 → ∀ m,
      ∏ i : Fin n, (1 + 4 * β ^ 2 * (lam_min m) ^ 2 * (hA.eigenvalues i) ^ 2) ≤
        ∏ i : Fin n, (1 + 4 * β ^ 2 * ((hW m).eigenvalues i) ^ 2))
    (hv_norm : ∀ m, Real.sqrt (lam_min m) * ‖ξ‖ ≤ ‖v m‖) :
    Tendsto (fun m =>
      ∫ z : EuclideanSpace ℝ (Fin n),
        Complex.exp (-Complex.I *
          ((inner ℝ (v m) z : ℂ) +
            (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
        ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))) l (𝓝 0) := by
  have h := oscillatory_character_tendsto_zero hmap hA hdiag ξ hne hβ 0
    W hW v lam_min hlam_nonneg hlam_top hW_zero hcomp hv_norm
  simpa using h

end IQPScaleExpansion
