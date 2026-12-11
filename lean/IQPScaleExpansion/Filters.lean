/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import Mathlib.Data.Fin.Basic
public import Mathlib.Basic.Real.Basic
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Algebra of the Filter Class (Proposition 4.1)

Formalizes `prop:filters` in spectral coordinates `c_m = v_mᵀ y` for eigenvalues `μ_m ≥ 0`:
1. Weight-norm and RKHS-norm contraction for contractive filters `φ ∈ 𝒢_λ`.
2. Exact nonnegative training-MSE penalty of cutoff-`k` truncated Tikhonov (TT).
3. Weight-norm and RKHS-norm bounds for bounded-gain filters (e.g. TSVD).
-/

public section

namespace IQPScaleExpansion

/-- Tikhonov spectral filter `φ_{λ,m} = (μ_m + λ)⁻¹`. -/
@[expose] noncomputable def tikhonovFilter {N : ℕ} (lam : ℝ) (mu : Fin N → ℝ) (m : Fin N) : ℝ :=
  1 / (mu m + lam)

/-- Contractive filter class `𝒢_λ`: `0 ≤ φ_m ≤ φ_{λ,m}` for every mode `m`. -/
@[expose] def IsContractive {N : ℕ} (lam : ℝ) (mu phi : Fin N → ℝ) : Prop :=
  ∀ m : Fin N, 0 ≤ phi m ∧ phi m ≤ tikhonovFilter lam mu m

/-- Cutoff-`k` truncated Tikhonov filter keeping modes `m.val < k`. -/
@[expose] noncomputable def ttFilter {N : ℕ} (lam : ℝ) (mu : Fin N → ℝ) (k : ℕ) (m : Fin N) : ℝ :=
  if m.val < k then tikhonovFilter lam mu m else 0

/-- Empirical target norm squared `‖y‖_{μ_N}^2 = (1/N) ∑_m (v_mᵀ y)^2`. -/
@[expose] noncomputable def empNormSq (N : ℕ) (c : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ m : Fin N, (c m) ^ 2

/-- Scaled weight norm squared `N ‖a_φ‖_2^2 = (1/N) ∑_m φ_m^2 (v_mᵀ y)^2`. -/
@[expose] noncomputable def scaledWeightNormSq (N : ℕ) (phi c : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ m : Fin N, (phi m) ^ 2 * (c m) ^ 2

/-- RKHS norm squared `‖f̂_φ‖_{ℋ_K}^2 = (1/N) ∑_m μ_m φ_m^2 (v_mᵀ y)^2`. -/
@[expose] noncomputable def rkhsNormSqFilter (N : ℕ) (mu phi c : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ m : Fin N, mu m * (phi m) ^ 2 * (c m) ^ 2

/-- Empirical training MSE `(1/N) ‖y - K a_φ‖_2^2 = (1/N) ∑_m (1 - μ_m φ_m)^2 (v_mᵀ y)^2`. -/
@[expose] noncomputable def trainMse (N : ℕ) (mu phi c : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ m : Fin N, (1 - mu m * phi m) ^ 2 * (c m) ^ 2

private lemma tikhonov_sq_le {t lam : ℝ} (ht : 0 ≤ t) (hlam : 0 < lam) :
    (1 / (t + lam)) ^ 2 ≤ 1 / lam ^ 2 := by
  have h : 1 / (t + lam) ≤ 1 / lam := one_div_le_one_div_of_le hlam (by linarith)
  have hnn : 0 ≤ 1 / (t + lam) := by positivity
  calc
    (1 / (t + lam)) ^ 2 ≤ (1 / lam) ^ 2 := by nlinarith
    _ = 1 / lam ^ 2 := by ring

private lemma tikhonov_rkhs_bound {t lam : ℝ} (ht : 0 ≤ t) (hlam : 0 < lam) :
    t * (1 / (t + lam)) ^ 2 ≤ 1 / (4 * lam) := by
  have hpos : 0 < t + lam := by linarith
  have hsq : 0 ≤ (t - lam) ^ 2 := sq_nonneg (t - lam)
  have hmul : 4 * lam * t ≤ (t + lam) ^ 2 := by nlinarith
  have hinv : 0 ≤ (1 / (t + lam)) ^ 2 / (4 * lam) := by positivity
  have h := mul_le_mul_of_nonneg_right hmul hinv
  have h1 : 4 * lam * t * ((1 / (t + lam)) ^ 2 / (4 * lam)) = t * (1 / (t + lam)) ^ 2 := by
    field_simp
  have h2 : (t + lam) ^ 2 * ((1 / (t + lam)) ^ 2 / (4 * lam)) = 1 / (4 * lam) := by
    field_simp
  linarith

/-- Proposition 4.1(1a): Contractive filters satisfy
`N ‖a_φ‖_2^2 ≤ N ‖a_{φ_λ}‖_2^2 ≤ ‖y‖_{μ_N}^2 / λ^2`. -/
theorem contractive_weight_norm_sq_le {N : ℕ} {lam : ℝ} {mu phi c : Fin N → ℝ}
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m) (hphi : IsContractive lam mu phi) :
    scaledWeightNormSq N phi c ≤ scaledWeightNormSq N (tikhonovFilter lam mu) c ∧
      scaledWeightNormSq N (tikhonovFilter lam mu) c ≤ empNormSq N c / lam ^ 2 := by
  have hN : 0 ≤ (1 : ℝ) / N := by positivity
  constructor
  · unfold scaledWeightNormSq
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => ?_) hN
    have hsq : (phi m) ^ 2 ≤ (tikhonovFilter lam mu m) ^ 2 := by
      nlinarith [(hphi m).1, (hphi m).2]
    exact mul_le_mul_of_nonneg_right hsq (sq_nonneg _)
  · have hsum :
        ∑ m : Fin N, (tikhonovFilter lam mu m) ^ 2 * (c m) ^ 2 ≤
          ∑ m : Fin N, (1 / lam ^ 2) * (c m) ^ 2 := by
      refine Finset.sum_le_sum fun m _ => ?_
      exact mul_le_mul_of_nonneg_right (tikhonov_sq_le (hmu m) hlam) (sq_nonneg _)
    rw [← Finset.mul_sum] at hsum
    unfold scaledWeightNormSq empNormSq
    calc
      (1 : ℝ) / N * ∑ m : Fin N, (tikhonovFilter lam mu m) ^ 2 * (c m) ^ 2
          ≤ (1 : ℝ) / N * ((1 / lam ^ 2) * ∑ m : Fin N, (c m) ^ 2) :=
        mul_le_mul_of_nonneg_left hsum hN
      _ = (1 : ℝ) / N * (∑ m : Fin N, (c m) ^ 2) / lam ^ 2 := by ring

/-- Proposition 4.1(1b): Contractive filters satisfy
`‖f̂_φ‖_{ℋ_K}^2 ≤ ‖f̂_{φ_λ}‖_{ℋ_K}^2 ≤ ‖y‖_{μ_N}^2 / (4λ)`. -/
theorem contractive_rkhs_norm_sq_le {N : ℕ} {lam : ℝ} {mu phi c : Fin N → ℝ}
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m) (hphi : IsContractive lam mu phi) :
    rkhsNormSqFilter N mu phi c ≤ rkhsNormSqFilter N mu (tikhonovFilter lam mu) c ∧
      rkhsNormSqFilter N mu (tikhonovFilter lam mu) c ≤ empNormSq N c / (4 * lam) := by
  have hN : 0 ≤ (1 : ℝ) / N := by positivity
  constructor
  · unfold rkhsNormSqFilter
    refine mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => ?_) hN
    have hsq : (phi m) ^ 2 ≤ (tikhonovFilter lam mu m) ^ 2 := by
      nlinarith [(hphi m).1, (hphi m).2]
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left hsq (hmu m)) (sq_nonneg _)
  · have hsum :
        ∑ m : Fin N, mu m * (tikhonovFilter lam mu m) ^ 2 * (c m) ^ 2 ≤
          ∑ m : Fin N, (1 / (4 * lam)) * (c m) ^ 2 := by
      refine Finset.sum_le_sum fun m _ => ?_
      exact mul_le_mul_of_nonneg_right (tikhonov_rkhs_bound (hmu m) hlam) (sq_nonneg _)
    rw [← Finset.mul_sum] at hsum
    unfold rkhsNormSqFilter empNormSq
    calc
      (1 : ℝ) / N * ∑ m : Fin N, mu m * (tikhonovFilter lam mu m) ^ 2 * (c m) ^ 2
          ≤ (1 : ℝ) / N * ((1 / (4 * lam)) * ∑ m : Fin N, (c m) ^ 2) :=
        mul_le_mul_of_nonneg_left hsum hN
      _ = (1 : ℝ) / N * (∑ m : Fin N, (c m) ^ 2) / (4 * lam) := by ring

/-- Proposition 4.1(2): Exact nonnegative training-MSE penalty of cutoff-`k` TT over Tikhonov. -/
theorem tt_training_penalty {N : ℕ} {lam : ℝ} {mu c : Fin N → ℝ} (k : ℕ)
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m) :
    trainMse N mu (ttFilter lam mu k) c - trainMse N mu (tikhonovFilter lam mu) c =
      (1 / (N : ℝ)) *
        ∑ m ∈ Finset.univ.filter (fun m : Fin N => k ≤ m.val),
          (1 - (lam / (mu m + lam)) ^ 2) * (c m) ^ 2 ∧
      0 ≤ trainMse N mu (ttFilter lam mu k) c - trainMse N mu (tikhonovFilter lam mu) c := by
  have heq :
      trainMse N mu (ttFilter lam mu k) c - trainMse N mu (tikhonovFilter lam mu) c =
        (1 / (N : ℝ)) *
          ∑ m ∈ Finset.univ.filter (fun m : Fin N => k ≤ m.val),
            (1 - (lam / (mu m + lam)) ^ 2) * (c m) ^ 2 := by
    unfold trainMse
    rw [← mul_sub, ← Finset.sum_sub_distrib]
    congr 1
    rw [Finset.sum_filter]
    refine Finset.sum_congr rfl fun m _ => ?_
    have hpos : mu m + lam ≠ 0 := by linarith [hmu m]
    by_cases hmk : m.val < k
    · have hnot : ¬ k ≤ m.val := by omega
      simp [ttFilter, hmk, hnot]
    · have hge : k ≤ m.val := by omega
      simp only [ttFilter, tikhonovFilter, hmk, hge, ↓reduceIte, mul_zero, sub_zero, one_pow,
        one_mul]
      have hres : 1 - mu m * (1 / (mu m + lam)) = lam / (mu m + lam) := by
        field_simp [hpos]
        ring
      rw [hres]
      ring
  refine ⟨heq, ?_⟩
  rw [heq]
  refine mul_nonneg (by positivity) (Finset.sum_nonneg fun m _ => ?_)
  have hpos : 0 < mu m + lam := by linarith [hmu m]
  have hle : lam / (mu m + lam) ≤ 1 := (div_le_one hpos).mpr (by linarith [hmu m])
  have hnn : 0 ≤ lam / (mu m + lam) := by positivity
  exact mul_nonneg (by nlinarith) (sq_nonneg _)

/-- Proposition 4.1(3a): Bounded-gain filters (`0 ≤ φ_m ≤ C`) satisfy
`N ‖a_φ‖_2^2 ≤ C^2 ‖y‖_{μ_N}^2`. -/
theorem bounded_gain_weight_norm_sq {N : ℕ} {C : ℝ} {phi c : Fin N → ℝ}
    (hphi : ∀ m, 0 ≤ phi m ∧ phi m ≤ C) :
    scaledWeightNormSq N phi c ≤ C ^ 2 * empNormSq N c := by
  have hsum :
      ∑ m : Fin N, (phi m) ^ 2 * (c m) ^ 2 ≤ ∑ m : Fin N, C ^ 2 * (c m) ^ 2 := by
    refine Finset.sum_le_sum fun m _ => ?_
    have hsq : (phi m) ^ 2 ≤ C ^ 2 := by nlinarith [(hphi m).1, (hphi m).2]
    exact mul_le_mul_of_nonneg_right hsq (sq_nonneg _)
  rw [← Finset.mul_sum] at hsum
  unfold scaledWeightNormSq empNormSq
  have hN : 0 ≤ (1 : ℝ) / N := by positivity
  calc
    (1 : ℝ) / N * ∑ m : Fin N, (phi m) ^ 2 * (c m) ^ 2
        ≤ (1 : ℝ) / N * (C ^ 2 * ∑ m : Fin N, (c m) ^ 2) :=
      mul_le_mul_of_nonneg_left hsum hN
    _ = C ^ 2 * ((1 : ℝ) / N * ∑ m : Fin N, (c m) ^ 2) := by ring

/-- Proposition 4.1(3b): Bounded-gain filters with `φ_m μ_m ≤ 1` satisfy
`‖f̂_φ‖_{ℋ_K}^2 ≤ C ‖y‖_{μ_N}^2`. -/
theorem bounded_gain_rkhs_norm_sq {N : ℕ} {C : ℝ} {mu phi c : Fin N → ℝ}
    (hphi : ∀ m, 0 ≤ phi m ∧ phi m ≤ C) (hprod : ∀ m, phi m * mu m ≤ 1) :
    rkhsNormSqFilter N mu phi c ≤ C * empNormSq N c := by
  have hsum :
      ∑ m : Fin N, mu m * (phi m) ^ 2 * (c m) ^ 2 ≤ ∑ m : Fin N, C * (c m) ^ 2 := by
    refine Finset.sum_le_sum fun m _ => ?_
    have hbound : mu m * (phi m) ^ 2 ≤ C := by
      calc
        mu m * (phi m) ^ 2 = (phi m * mu m) * phi m := by ring
        _ ≤ 1 * phi m := mul_le_mul_of_nonneg_right (hprod m) (hphi m).1
        _ = phi m := one_mul _
        _ ≤ C := (hphi m).2
    exact mul_le_mul_of_nonneg_right hbound (sq_nonneg _)
  rw [← Finset.mul_sum] at hsum
  unfold rkhsNormSqFilter empNormSq
  have hN : 0 ≤ (1 : ℝ) / N := by positivity
  calc
    (1 : ℝ) / N * ∑ m : Fin N, mu m * (phi m) ^ 2 * (c m) ^ 2
        ≤ (1 : ℝ) / N * (C * ∑ m : Fin N, (c m) ^ 2) :=
      mul_le_mul_of_nonneg_left hsum hN
    _ = C * ((1 : ℝ) / N * ∑ m : Fin N, (c m) ^ 2) := by ring

end IQPScaleExpansion
