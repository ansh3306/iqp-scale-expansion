/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import Mathlib.Analysis.Matrix.PosDef
public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.MeanInequalities
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.LinearAlgebra.Matrix.Charpoly.Basic
import Mathlib.Tactic

/-!
# Rank and Determinant Bounds (Lemma A.3)

Formalizes `lem:sv`:
1. `rank_ge_two_of_trace_zero`: Any nonzero real Hermitian matrix `A` with zero trace
   satisfies `2 ≤ A.rank`.
2. `int_hermitian_prod_nonzero_eigenvalues_sq_ge_one`: If `A = A_Z.map Int.cast` is a
   real Hermitian matrix with integer entries, the product of squares of its nonzero
   eigenvalues is at least `1`.
3. `prod_one_add_mul_ge_pow`: For `c ≥ 0` and `x : ι → ℝ` positive on `s` with
   `1 ≤ ∏ i ∈ s, x i`, `(1 + c) ^ s.card ≤ ∏ i ∈ s, (1 + c * x i)`.
4. `lem_sv_det_bound`: Full statement of Lemma A.3 (2),
   `det (1 + 4 β^2 W^2) ^ (-1/4) ≤ (1 + 4 β^2 λ_min^2) ^ (-r/4) ≤ (1 + 4 β^2 λ_min^2) ^ (-1/2)`.
-/

public section

namespace IQPScaleExpansion

open Matrix Finset Polynomial

private lemma hermitian_rank_eq_card_nonzero {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) :
    A.rank = (Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0)).card := by
  rw [hA.rank_eq_rank_diagonal, Matrix.rank_diagonal, Fintype.card_subtype]

/-- Lemma A.3 (1): A nonzero Hermitian matrix over `ℝ` with zero trace has rank at least `2`. -/
theorem rank_ge_two_of_trace_zero {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) (hA_ne : A ≠ 0) (hTr : A.trace = 0) :
    2 ≤ A.rank := by
  have heig_sum : ∑ i : Fin n, hA.eigenvalues i = 0 := by
    simpa [hA.trace_eq_sum_eigenvalues] using hTr
  have hex_pos : ∃ i : Fin n, 0 < hA.eigenvalues i := by
    by_contra hall
    push Not at hall
    have heig_zero : ∀ i : Fin n, hA.eigenvalues i = 0 := by
      intro i
      have hi_le : hA.eigenvalues i ≤ 0 := hall i
      have hi_ge : 0 ≤ hA.eigenvalues i := by
        by_contra hlt
        push Not at hlt
        have hlt_sum : ∑ j : Fin n, hA.eigenvalues j < 0 := by
          have hpos : 0 < ∑ j : Fin n, (-hA.eigenvalues j) :=
            Finset.sum_pos' (fun j _ => neg_nonneg.mpr (hall j))
              ⟨i, Finset.mem_univ i, neg_pos.mpr hlt⟩
          rw [Finset.sum_neg_distrib] at hpos
          linarith
        linarith
      linarith
    have hdiag_zero :
        diagonal (RCLike.ofReal (K := ℝ) ∘ hA.eigenvalues) =
          (0 : Matrix (Fin n) (Fin n) ℝ) := by
      ext i j
      simp [Matrix.diagonal_apply, heig_zero]
    have hA_zero : A = 0 := by
      rw [hA.spectral_theorem, hdiag_zero, map_zero]
    exact hA_ne hA_zero
  have hex_neg : ∃ j : Fin n, hA.eigenvalues j < 0 := by
    by_contra hall
    push Not at hall
    have heig_zero : ∀ i : Fin n, hA.eigenvalues i = 0 := by
      intro i
      have hi_ge : 0 ≤ hA.eigenvalues i := hall i
      have hi_le : hA.eigenvalues i ≤ 0 := by
        by_contra hgt
        push Not at hgt
        have hgt_sum : 0 < ∑ j : Fin n, hA.eigenvalues j :=
          Finset.sum_pos' (fun j _ => hall j) ⟨i, Finset.mem_univ i, hgt⟩
        linarith
      linarith
    have hdiag_zero :
        diagonal (RCLike.ofReal (K := ℝ) ∘ hA.eigenvalues) =
          (0 : Matrix (Fin n) (Fin n) ℝ) := by
      ext i j
      simp [Matrix.diagonal_apply, heig_zero]
    have hA_zero : A = 0 := by
      rw [hA.spectral_theorem, hdiag_zero, map_zero]
    exact hA_ne hA_zero
  obtain ⟨i_pos, hi_pos⟩ := hex_pos
  obtain ⟨j_neg, hj_neg⟩ := hex_neg
  have hij_ne : i_pos ≠ j_neg := by
    rintro rfl
    linarith
  have hmem_pos : i_pos ∈ Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ i_pos, ne_of_gt hi_pos⟩
  have hmem_neg : j_neg ∈ Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0) :=
    Finset.mem_filter.mpr ⟨Finset.mem_univ j_neg, ne_of_lt hj_neg⟩
  have hcard_ge : 2 ≤ (Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0)).card := by
    have hsub : ({i_pos, j_neg} : Finset (Fin n)) ⊆
        Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0) := by
      intro x hx
      rcases Finset.mem_insert.mp hx with rfl | hx'
      · exact hmem_pos
      · rcases Finset.mem_singleton.mp hx' with rfl
        exact hmem_neg
    have hcard_pair : ({i_pos, j_neg} : Finset (Fin n)).card = 2 :=
      Finset.card_pair hij_ne
    linarith [Finset.card_le_card hsub]
  rw [hermitian_rank_eq_card_nonzero hA]
  exact hcard_ge

/-- Corollary of `rank_ge_two_of_trace_zero` for zero-diagonal symmetric matrices. -/
theorem rank_ge_two_of_diag_zero {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) (hA_ne : A ≠ 0) (hdiag : ∀ i : Fin n, A i i = 0) :
    2 ≤ A.rank :=
  rank_ge_two_of_trace_zero hA hA_ne (by simp [Matrix.trace, hdiag])

/-- Lemma A.3 (2) exponent ordering: For `2 ≤ r`, raising `b ≥ 1` to `-(r / 4)` is at most
raising `b` to `-(1 / 2)` and at most raising `b` to `-(1 / 4)`. -/
theorem rpow_neg_div_four_le {b : ℝ} (hb : 1 ≤ b) {r : ℕ} (hr : 2 ≤ r) :
    b ^ (-((r : ℝ) / 4)) ≤ b ^ (-(1 / 2 : ℝ)) ∧
      b ^ (-((r : ℝ) / 4)) ≤ b ^ (-(1 / 4 : ℝ)) := by
  have hr_real : (2 : ℝ) ≤ (r : ℝ) := by exact_mod_cast hr
  have hexp_half : -((r : ℝ) / 4) ≤ -(1 / 2 : ℝ) := by linarith
  have hexp_qtr : -((r : ℝ) / 4) ≤ -(1 / 4 : ℝ) := by linarith
  exact ⟨Real.rpow_le_rpow_of_exponent_le hb hexp_half,
    Real.rpow_le_rpow_of_exponent_le hb hexp_qtr⟩

/-- Determinant of a real Hermitian matrix equals the product of its eigenvalues. -/
lemma det_eq_prod_eigenvalues_real {n : ℕ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hA : A.IsHermitian) :
    A.det = ∏ i : Fin n, hA.eigenvalues i := by
  simpa using hA.det_eq_prod_eigenvalues (𝕜 := ℝ)

/-- Integer-determinant bound: If `A = A_Z.map Int.cast` is a real Hermitian matrix with
integer entries, the product of squares of its nonzero eigenvalues is at least `1`. -/
theorem int_hermitian_prod_nonzero_eigenvalues_sq_ge_one {n : ℕ}
    {A_Z : Matrix (Fin n) (Fin n) ℤ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hmap : A = A_Z.map (Int.cast : ℤ → ℝ)) (hA : A.IsHermitian) :
    let S := Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0)
    (1 : ℝ) ≤ ∏ i ∈ S, (hA.eigenvalues i) ^ 2 := by
  intro S
  set S0 := Finset.univ.filter (fun i : Fin n => hA.eigenvalues i = 0)
  have hchar_map : A.charpoly = A_Z.charpoly.map (Int.castRingHom ℝ) := by
    have hmap' : A = A_Z.map (Int.castRingHom ℝ) := hmap
    rw [hmap']
    exact Matrix.charpoly_map A_Z (Int.castRingHom ℝ)
  have hchar_prod : A.charpoly = ∏ i : Fin n, (X - C (hA.eigenvalues i)) := by
    simpa using hA.charpoly_eq (𝕜 := ℝ)
  have hsplit :
      (∏ i : Fin n, (X - C (hA.eigenvalues i))) =
        X ^ S0.card * ∏ i ∈ S, (X - C (hA.eigenvalues i)) := by
    rw [← Finset.prod_filter_mul_prod_filter_not Finset.univ
      (fun i : Fin n => hA.eigenvalues i = 0)
      (fun i : Fin n => (X - C (hA.eigenvalues i)))]
    congr 1
    calc
      ∏ i ∈ S0, (X - C (hA.eigenvalues i)) = ∏ _i ∈ S0, (X : ℝ[X]) := by
        refine Finset.prod_congr rfl fun i hi => ?_
        have hi0 : hA.eigenvalues i = 0 := (Finset.mem_filter.mp hi).2
        simp [hi0]
      _ = X ^ S0.card := by rw [Finset.prod_const]
  have hcoeff :
      A.charpoly.coeff S0.card = ∏ i ∈ S, (-hA.eigenvalues i) := by
    rw [hchar_prod, hsplit, Polynomial.coeff_X_pow_mul']
    simp only [le_refl, ↓reduceIte, tsub_self, Polynomial.coeff_zero_eq_eval_zero,
      Polynomial.eval_prod, Polynomial.eval_sub, Polynomial.eval_X, Polynomial.eval_C,
      zero_sub]
  have hcoeff_int :
      ((A_Z.charpoly.coeff S0.card : ℤ) : ℝ) = ∏ i ∈ S, (-hA.eigenvalues i) := by
    rw [← hcoeff, hchar_map, Polynomial.coeff_map]
    rfl
  set m : ℤ := A_Z.charpoly.coeff S0.card
  have hm_ne : m ≠ 0 := by
    intro hm0
    have hprod0 : ∏ i ∈ S, (-hA.eigenvalues i) = 0 := by
      rw [← hcoeff_int, hm0, Int.cast_zero]
    rw [Finset.prod_eq_zero_iff] at hprod0
    obtain ⟨i, hiS, hi0⟩ := hprod0
    exact (Finset.mem_filter.mp hiS).2 (neg_eq_zero.mp hi0)
  have hm_sq_ge : (1 : ℤ) ≤ m ^ 2 := by
    have h1 : (1 : ℤ) ≤ |m| := Int.one_le_abs hm_ne
    nlinarith [sq_abs m]
  have hm_sq_real : (1 : ℝ) ≤ ((m : ℝ) ^ 2) := by
    exact_mod_cast hm_sq_ge
  have hsq_eq : (m : ℝ) ^ 2 = ∏ i ∈ S, (hA.eigenvalues i) ^ 2 := by
    rw [hcoeff_int, ← Finset.prod_pow]
    refine Finset.prod_congr rfl fun i _ => by ring
  linarith

private lemma finset_prod_rpow_nonneg {ι : Type*} (s : Finset ι) (f : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) (p : ℝ) :
    (∏ i ∈ s, f i) ^ p = ∏ i ∈ s, (f i) ^ p := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have ha0 : 0 ≤ f a := hf a (Finset.mem_insert_self a t)
    have ht0 : 0 ≤ ∏ i ∈ t, f i :=
      Finset.prod_nonneg fun i hi => hf i (Finset.mem_insert_of_mem hi)
    rw [Real.mul_rpow ha0 ht0, ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))]

/-- Weighted AM-GM / Jensen bound for `t ↦ log (1 + c e^t)` in multiplicative form:
if `c ≥ 0`, `x i > 0` on nonempty `s`, and `1 ≤ ∏ i ∈ s, x i`, then
`(1 + c) ^ s.card ≤ ∏ i ∈ s, (1 + c * x i)`. -/
theorem prod_one_add_mul_ge_pow {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    {c : ℝ} (hc : 0 ≤ c) {x : ι → ℝ} (hx : ∀ i ∈ s, 0 < x i)
    (hprod : 1 ≤ ∏ i ∈ s, x i) :
    (1 + c) ^ s.card ≤ ∏ i ∈ s, (1 + c * x i) := by
  set r : ℝ := (s.card : ℝ)
  have hr_pos : 0 < r := Nat.cast_pos.mpr hs.card_pos
  set w : ι → ℝ := fun _ => 1 / r
  have hw_nonneg : ∀ i ∈ s, 0 ≤ w i := fun _ _ => by positivity
  have hw_sum : ∑ i ∈ s, w i = 1 := by
    simp only [w, r, Finset.sum_const, nsmul_eq_mul, one_div]
    exact mul_inv_cancel₀ (ne_of_gt hr_pos)
  set a : ι → ℝ := fun i => (1 + c * x i)⁻¹
  set b : ι → ℝ := fun i => (c * x i) * (1 + c * x i)⁻¹
  have hden_pos : ∀ i ∈ s, 0 < 1 + c * x i := fun i hi => by
    have := hx i hi
    positivity
  have ha_nonneg : ∀ i ∈ s, 0 ≤ a i := fun i hi => inv_nonneg.mpr (le_of_lt (hden_pos i hi))
  have hb_nonneg : ∀ i ∈ s, 0 ≤ b i := fun i hi =>
    mul_nonneg (mul_nonneg hc (le_of_lt (hx i hi))) (ha_nonneg i hi)
  have h_amgm_a := Real.geom_mean_le_arith_mean_weighted s w a hw_nonneg hw_sum ha_nonneg
  have h_amgm_b := Real.geom_mean_le_arith_mean_weighted s w b hw_nonneg hw_sum hb_nonneg
  have hsum_ab : (∑ i ∈ s, w i * a i) + (∑ i ∈ s, w i * b i) = 1 := by
    rw [← Finset.sum_add_distrib]
    calc
      ∑ i ∈ s, (w i * a i + w i * b i) = ∑ i ∈ s, w i := by
        refine Finset.sum_congr rfl fun i hi => ?_
        have hne : 1 + c * x i ≠ 0 := ne_of_gt (hden_pos i hi)
        dsimp only [a, b]
        field_simp [hne]
      _ = 1 := hw_sum
  have h_le_one : (∏ i ∈ s, a i ^ w i) + (∏ i ∈ s, b i ^ w i) ≤ 1 := by linarith
  set P : ℝ := ∏ i ∈ s, (1 + c * x i) ^ w i
  have hP_pos : 0 < P := Finset.prod_pos fun i hi => Real.rpow_pos_of_pos (hden_pos i hi) _
  have hPa : P * (∏ i ∈ s, a i ^ w i) = 1 := by
    rw [← Finset.prod_mul_distrib]
    calc
      ∏ i ∈ s, (1 + c * x i) ^ w i * a i ^ w i
          = ∏ i ∈ s, ((1 + c * x i) * a i) ^ w i := by
            refine Finset.prod_congr rfl fun i hi =>
              (Real.mul_rpow (le_of_lt (hden_pos i hi)) (ha_nonneg i hi)).symm
      _ = ∏ i ∈ s, (1 : ℝ) ^ w i := by
            refine Finset.prod_congr rfl fun i hi => ?_
            rw [mul_inv_cancel₀ (ne_of_gt (hden_pos i hi))]
      _ = 1 := by simp
  have hPb : P * (∏ i ∈ s, b i ^ w i) = ∏ i ∈ s, (c * x i) ^ w i := by
    rw [← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i hi => ?_
    rw [← Real.mul_rpow (le_of_lt (hden_pos i hi)) (hb_nonneg i hi)]
    dsimp only [b]
    rw [← mul_assoc, mul_comm (1 + c * x i), mul_assoc,
      mul_inv_cancel₀ (ne_of_gt (hden_pos i hi)), mul_one]
  have hc_le_Pb : c ≤ ∏ i ∈ s, (c * x i) ^ w i := by
    have hprod_eq : ∏ i ∈ s, (c * x i) ^ w i =
        (∏ i ∈ s, c ^ w i) * (∏ i ∈ s, (x i) ^ w i) := by
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun i hi =>
        Real.mul_rpow hc (le_of_lt (hx i hi))
    have hc_prod : ∏ i ∈ s, c ^ w i = c := by
      rcases eq_or_lt_of_le hc with rfl | hc_pos
      · simp [w, ne_of_gt hr_pos, Finset.prod_const, hs.card_pos.ne']
      · rw [← Real.rpow_sum_of_pos hc_pos, hw_sum, Real.rpow_one]
    have hx_prod : (1 : ℝ) ≤ ∏ i ∈ s, (x i) ^ w i := by
      have h1 : (∏ i ∈ s, x i) ^ (1 / r) = ∏ i ∈ s, (x i) ^ (1 / r) :=
        finset_prod_rpow_nonneg s x (fun i hi => le_of_lt (hx i hi)) (1 / r)
      rw [← h1]
      exact Real.one_le_rpow hprod (by positivity)
    rw [hprod_eq, hc_prod]
    nlinarith
  have h1c_le_P : 1 + c ≤ P := by
    have hmul : P * ((∏ i ∈ s, a i ^ w i) + (∏ i ∈ s, b i ^ w i)) ≤ P * 1 :=
      mul_le_mul_of_nonneg_left h_le_one (le_of_lt hP_pos)
    rw [mul_add, hPa, hPb, mul_one] at hmul
    linarith
  have hpow_le : (1 + c) ^ s.card ≤ P ^ s.card :=
    pow_le_pow_left₀ (by positivity) h1c_le_P s.card
  have hP_pow : P ^ s.card = ∏ i ∈ s, (1 + c * x i) := by
    dsimp only [P, w]
    rw [← Finset.prod_pow]
    refine Finset.prod_congr rfl fun i hi => ?_
    rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt (hden_pos i hi))]
    have hmul1 : (1 / r) * (s.card : ℝ) = 1 := by
      dsimp only [r]
      field_simp [ne_of_gt hr_pos]
    rw [hmul1, Real.rpow_one]
  rwa [hP_pow] at hpow_le

/-- Lemma A.3 (2) core bound: If `A = A_Z.map Int.cast` is a nonzero symmetric zero-diagonal
matrix with rank `r = A.rank` and `W` is Hermitian with
`∏ i, (1 + 4 β^2 λ_min^2 (hA.eigenvalues i)^2) ≤ ∏ i, (1 + 4 β^2 (hW.eigenvalues i)^2)`,
then for every `β > 0`,
`(∏ i, (1 + 4 β^2 (hW.eigenvalues i)^2)) ^ (-1/4) ≤ (1 + 4 β^2 λ_min^2) ^ (-r/4)
   ≤ (1 + 4 β^2 λ_min^2) ^ (-1/2)`. -/
theorem lem_sv_det_bound {n : ℕ}
    {A_Z : Matrix (Fin n) (Fin n) ℤ} {A W : Matrix (Fin n) (Fin n) ℝ}
    (hmap : A = A_Z.map (Int.cast : ℤ → ℝ))
    (hA : A.IsHermitian) (hA_ne : A ≠ 0) (hdiag : ∀ i : Fin n, A i i = 0)
    (hW : W.IsHermitian) {β lam_min : ℝ}
    (hcomp : ∏ i : Fin n, (1 + 4 * β ^ 2 * lam_min ^ 2 * (hA.eigenvalues i) ^ 2) ≤
      ∏ i : Fin n, (1 + 4 * β ^ 2 * (hW.eigenvalues i) ^ 2)) :
    (∏ i : Fin n, (1 + 4 * β ^ 2 * (hW.eigenvalues i) ^ 2)) ^ (-(1 / 4 : ℝ)) ≤
      (1 + 4 * β ^ 2 * lam_min ^ 2) ^ (-((A.rank : ℝ) / 4)) ∧
    (1 + 4 * β ^ 2 * lam_min ^ 2) ^ (-((A.rank : ℝ) / 4)) ≤
      (1 + 4 * β ^ 2 * lam_min ^ 2) ^ (-(1 / 2 : ℝ)) := by
  have hr2 : 2 ≤ A.rank := rank_ge_two_of_diag_zero hA hA_ne hdiag
  set S := Finset.univ.filter (fun i : Fin n => hA.eigenvalues i ≠ 0)
  have hScard : S.card = A.rank := (hermitian_rank_eq_card_nonzero hA).symm
  have hSne : S.Nonempty := Finset.card_pos.mp (by omega)
  set c : ℝ := 4 * β ^ 2 * lam_min ^ 2
  have hc : 0 ≤ c := by positivity
  have hprod_ge1 : (1 : ℝ) ≤ ∏ i ∈ S, (hA.eigenvalues i) ^ 2 :=
    int_hermitian_prod_nonzero_eigenvalues_sq_ge_one hmap hA
  have hx_pos : ∀ i ∈ S, 0 < (hA.eigenvalues i) ^ 2 := fun i hi =>
    sq_pos_of_ne_zero (Finset.mem_filter.mp hi).2
  have hpow_le_S : (1 + c) ^ S.card ≤ ∏ i ∈ S, (1 + c * (hA.eigenvalues i) ^ 2) :=
    prod_one_add_mul_ge_pow S hSne hc hx_pos hprod_ge1
  have hprod_S_eq :
      ∏ i ∈ S, (1 + c * (hA.eigenvalues i) ^ 2) =
        ∏ i : Fin n, (1 + c * (hA.eigenvalues i) ^ 2) := by
    rw [← Finset.prod_filter_mul_prod_filter_not Finset.univ
      (fun i : Fin n => hA.eigenvalues i ≠ 0)
      (fun i : Fin n => 1 + c * (hA.eigenvalues i) ^ 2)]
    have hrest :
        ∏ i ∈ Finset.univ.filter (fun i : Fin n => ¬hA.eigenvalues i ≠ 0),
          (1 + c * (hA.eigenvalues i) ^ 2) = 1 := by
      refine Finset.prod_eq_one fun i hi => ?_
      have hi0 : hA.eigenvalues i = 0 := not_not.mp (Finset.mem_filter.mp hi).2
      simp [hi0]
    rw [hrest, mul_one]
  have h1c_pow_le_W :
      (1 + c) ^ A.rank ≤ ∏ i : Fin n, (1 + 4 * β ^ 2 * (hW.eigenvalues i) ^ 2) := by
    calc
      (1 + c) ^ A.rank = (1 + c) ^ S.card := by rw [hScard]
      _ ≤ ∏ i ∈ S, (1 + c * (hA.eigenvalues i) ^ 2) := hpow_le_S
      _ = ∏ i : Fin n, (1 + c * (hA.eigenvalues i) ^ 2) := hprod_S_eq
      _ ≤ ∏ i : Fin n, (1 + 4 * β ^ 2 * (hW.eigenvalues i) ^ 2) := hcomp
  have h1c_ge1 : 1 ≤ 1 + c := by linarith
  have h1c_pos : 0 < 1 + c := by linarith
  have h1c_pow_pos : 0 < (1 + c) ^ A.rank := pow_pos h1c_pos A.rank
  constructor
  · have hrpow_le :
        (∏ i : Fin n, (1 + 4 * β ^ 2 * (hW.eigenvalues i) ^ 2)) ^ (-(1 / 4 : ℝ)) ≤
          ((1 + c) ^ A.rank) ^ (-(1 / 4 : ℝ)) :=
      Real.rpow_le_rpow_of_nonpos h1c_pow_pos h1c_pow_le_W (by norm_num)
    have hpow_simp :
        ((1 + c) ^ A.rank) ^ (-(1 / 4 : ℝ)) = (1 + c) ^ (-((A.rank : ℝ) / 4)) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (le_of_lt h1c_pos)]
      congr 1
      ring
    rwa [hpow_simp] at hrpow_le
  · exact (rpow_neg_div_four_le h1c_ge1 hr2).1

end IQPScaleExpansion
