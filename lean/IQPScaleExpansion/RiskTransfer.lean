/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.Filters
public import IQPScaleExpansion.Pullback
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Tactic

/-!
# Risk Transfer and Plug-In Mismatch (Proposition 5.2)

Formalizes `prop:risk`:
1. Setting B exact transfer under the coordinate bijection `u = S_test⁻¹ x`.
2. Caponnetto–De Vito empirical design error bound `(λ/4) ‖g_0‖_{ℋ_K}^2 + (σ_ε^2 / N) d_eff(λ)`.
3. Setting A target-mismatch two-sided triangle bound `|Δ_target - e| ≤ r ≤ e + Δ_target`.
4. Plug-in scale error: likelihood-ratio second-moment identity/expansion and product-kernel
   Lipschitz perturbation bound.
-/

public section

namespace IQPScaleExpansion

/-- Forward scaling map `u ↦ S u` for `S = diag(σ_1, ..., σ_n)`. -/
@[expose] noncomputable def scaleForward {n : ℕ} (S : ScaleVec n) (u : Fin n → ℝ) : Fin n → ℝ :=
  fun j => S.1 j * u j

lemma standardize_scaleForward {n : ℕ} (S : ScaleVec n) (u : Fin n → ℝ) :
    standardize (scaleForward S u) S = u := by
  funext j
  unfold standardize scaleForward
  exact mul_div_cancel_left₀ (u j) (ne_of_gt (S.2 j))

lemma scaleForward_standardize {n : ℕ} (S : ScaleVec n) (x : Fin n → ℝ) :
    scaleForward S (standardize x S) = x := by
  funext j
  unfold scaleForward standardize
  exact mul_div_cancel₀ (x j) (ne_of_gt (S.2 j))

/-- Coordinate bijection `u ↔ S u` on `ℝ^n`. -/
@[expose] noncomputable def scaleEquiv {n : ℕ} (S : ScaleVec n) : (Fin n → ℝ) ≃ (Fin n → ℝ) where
  toFun := scaleForward S
  invFun x := standardize x S
  left_inv := standardize_scaleForward S
  right_inv := scaleForward_standardize S

/-- Proposition 5.2(1): Under Setting B (`f_{0,S}(x) = g_0(S⁻¹ x)`), any weighted `L^2` risk of
`f̂^{adap}(x | S_test) = ĝ(S_test⁻¹ x)` over `x_m = S_test u_m` equals the `L^2` risk of `ĝ`
over `{u_m}`. -/
theorem settingB_exact_transfer {n M : ℕ} (S_test : ScaleVec n)
    (ghat g0 : (Fin n → ℝ) → ℝ) (w : Fin M → ℝ) (u : Fin M → Fin n → ℝ) :
    let f_adap : (Fin n → ℝ) → ℝ := fun x => ghat (standardize x S_test)
    let f0 : (Fin n → ℝ) → ℝ := fun x => g0 (standardize x S_test)
    ∑ m : Fin M, w m * (f_adap (scaleForward S_test (u m)) - f0 (scaleForward S_test (u m))) ^ 2 =
      ∑ m : Fin M, w m * (ghat (u m) - g0 (u m)) ^ 2 := by
  intro f_adap f0
  refine Finset.sum_congr rfl fun m _ => ?_
  dsimp only [f_adap, f0]
  rw [standardize_scaleForward]

/-- Effective dimension `d_eff(λ) = ∑_m μ̂_m / (μ̂_m + λ)`. -/
@[expose] noncomputable def effDim {N : ℕ} (lam : ℝ) (mu : Fin N → ℝ) : ℝ :=
  ∑ m : Fin N, mu m / (mu m + lam)

/-- Empirical design bias `(1/N) ∑_m (λ / (μ̂_m + λ))^2 c_m^2`. -/
@[expose] noncomputable def designBias {N : ℕ} (lam : ℝ) (mu c : Fin N → ℝ) : ℝ :=
  (1 / (N : ℝ)) * ∑ m : Fin N, (lam / (mu m + lam)) ^ 2 * (c m) ^ 2

/-- Empirical design variance `(σ_ε^2 / N) ∑_m (μ̂_m / (μ̂_m + λ))^2`. -/
@[expose] noncomputable def designVariance {N : ℕ} (lam sigmaSq : ℝ) (mu : Fin N → ℝ) : ℝ :=
  (sigmaSq / (N : ℝ)) * ∑ m : Fin N, (mu m / (mu m + lam)) ^ 2

private lemma bias_mode_bound {t lam : ℝ} (ht : 0 < t) (hlam : 0 < lam) :
    (lam / (t + lam)) ^ 2 ≤ (lam / 4) * (1 / t) := by
  have hpos : 0 < t + lam := by linarith
  have hsq : 0 ≤ (t - lam) ^ 2 := sq_nonneg (t - lam)
  have hmul : 4 * lam * t ≤ (t + lam) ^ 2 := by nlinarith
  have hinv : 0 ≤ lam / (4 * t * (t + lam) ^ 2) := by positivity
  have h := mul_le_mul_of_nonneg_right hmul hinv
  have h1 : 4 * lam * t * (lam / (4 * t * (t + lam) ^ 2)) = (lam / (t + lam)) ^ 2 := by
    field_simp
  have h2 : (t + lam) ^ 2 * (lam / (4 * t * (t + lam) ^ 2)) = (lam / 4) * (1 / t) := by
    field_simp
  linarith

/-- Proposition 5.2(2a): Bias bound `designBias λ μ c ≤ (λ / 4) ‖g_0‖_{ℋ_K}^2` when `c_m = 0` on
the kernel of `K`. -/
theorem designBias_le {N : ℕ} {lam : ℝ} {mu c : Fin N → ℝ}
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m) (hsupp : ∀ m, mu m = 0 → c m = 0) :
    designBias lam mu c ≤
      (lam / 4) * ((1 / (N : ℝ)) * ∑ m : Fin N, if 0 < mu m then (c m) ^ 2 / mu m else 0) := by
  unfold designBias
  have hsum :
      ∑ m : Fin N, (lam / (mu m + lam)) ^ 2 * (c m) ^ 2 ≤
        ∑ m : Fin N, (lam / 4) * (if 0 < mu m then (c m) ^ 2 / mu m else 0) := by
    refine Finset.sum_le_sum fun m _ => ?_
    by_cases hm : 0 < mu m
    · simp only [hm, ↓reduceIte]
      have hb := bias_mode_bound hm hlam
      calc
        (lam / (mu m + lam)) ^ 2 * (c m) ^ 2 ≤ ((lam / 4) * (1 / mu m)) * (c m) ^ 2 :=
          mul_le_mul_of_nonneg_right hb (sq_nonneg _)
        _ = (lam / 4) * ((c m) ^ 2 / mu m) := by ring
    · have hm0 : mu m = 0 := le_antisymm (not_lt.mp hm) (hmu m)
      simp [hm0, hsupp m hm0]
  rw [← Finset.mul_sum] at hsum
  have hN : 0 ≤ (1 : ℝ) / N := by positivity
  calc
    (1 : ℝ) / N * ∑ m : Fin N, (lam / (mu m + lam)) ^ 2 * (c m) ^ 2
        ≤ (1 : ℝ) / N * ((lam / 4) * ∑ m : Fin N, if 0 < mu m then (c m) ^ 2 / mu m else 0) :=
      mul_le_mul_of_nonneg_left hsum hN
    _ = (lam / 4) * ((1 : ℝ) / N * ∑ m : Fin N, if 0 < mu m then (c m) ^ 2 / mu m else 0) := by
      ring

/-- Proposition 5.2(2b): Variance bound `designVariance λ σ_ε^2 μ ≤ (σ_ε^2 / N) d_eff(λ)`. -/
theorem designVariance_le {N : ℕ} {lam sigmaSq : ℝ} {mu : Fin N → ℝ}
    (hlam : 0 < lam) (hsigma : 0 ≤ sigmaSq) (hmu : ∀ m, 0 ≤ mu m) :
    designVariance lam sigmaSq mu ≤ (sigmaSq / (N : ℝ)) * effDim lam mu := by
  unfold designVariance effDim
  have hsum :
      ∑ m : Fin N, (mu m / (mu m + lam)) ^ 2 ≤ ∑ m : Fin N, mu m / (mu m + lam) := by
    refine Finset.sum_le_sum fun m _ => ?_
    have hpos : 0 < mu m + lam := by linarith [hmu m]
    have hnn : 0 ≤ mu m / (mu m + lam) := div_nonneg (hmu m) (le_of_lt hpos)
    have hle : mu m / (mu m + lam) ≤ 1 := (div_le_one hpos).mpr (by linarith [hmu m])
    nlinarith
  exact mul_le_mul_of_nonneg_left hsum (div_nonneg hsigma (Nat.cast_nonneg N))

/-- Proposition 5.2(2c): Effective dimension bound `d_eff(λ) ≤ min(N, 4^n)` when at most `4^n`
eigenvalues are positive. -/
theorem effDim_le_min {n N : ℕ} {lam : ℝ} {mu : Fin N → ℝ}
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m)
    (hrank : (Finset.univ.filter (fun m : Fin N => 0 < mu m)).card ≤ 4 ^ n) :
    effDim lam mu ≤ min (N : ℝ) ((4 : ℝ) ^ n) := by
  unfold effDim
  have hterm : ∀ m : Fin N, mu m / (mu m + lam) ≤ 1 := fun m =>
    (div_le_one (by linarith [hmu m])).mpr (by linarith [hmu m])
  refine le_min ?_ ?_
  · calc
      ∑ m : Fin N, mu m / (mu m + lam) ≤ ∑ _m : Fin N, (1 : ℝ) :=
        Finset.sum_le_sum fun m _ => hterm m
      _ = N := by simp
  · have hsplit :
        ∑ m : Fin N, mu m / (mu m + lam) =
          ∑ m ∈ Finset.univ.filter (fun m : Fin N => 0 < mu m), mu m / (mu m + lam) := by
      symm
      refine Finset.sum_subset (Finset.filter_subset _ _) fun m _ hm => ?_
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_lt] at hm
      have hm0 : mu m = 0 := le_antisymm hm (hmu m)
      simp [hm0]
    rw [hsplit]
    calc
      ∑ m ∈ Finset.univ.filter (fun m : Fin N => 0 < mu m), mu m / (mu m + lam)
          ≤ ∑ _m ∈ Finset.univ.filter (fun m : Fin N => 0 < mu m), (1 : ℝ) :=
        Finset.sum_le_sum fun m _ => hterm m
      _ = ((Finset.univ.filter (fun m : Fin N => 0 < mu m)).card : ℝ) := by simp
      _ ≤ (4 : ℝ) ^ n := by exact_mod_cast hrank

/-- Proposition 5.2(2): Combined Caponnetto–De Vito empirical design error bound. -/
theorem empirical_design_error_bound {n N : ℕ} {lam sigmaSq : ℝ} {mu c : Fin N → ℝ}
    (hlam : 0 < lam) (hsigma : 0 ≤ sigmaSq) (hmu : ∀ m, 0 ≤ mu m)
    (hsupp : ∀ m, mu m = 0 → c m = 0)
    (hrank : (Finset.univ.filter (fun m : Fin N => 0 < mu m)).card ≤ 4 ^ n) :
    designBias lam mu c + designVariance lam sigmaSq mu ≤
      (lam / 4) * ((1 / (N : ℝ)) * ∑ m : Fin N, if 0 < mu m then (c m) ^ 2 / mu m else 0) +
        (sigmaSq / (N : ℝ)) * min (N : ℝ) ((4 : ℝ) ^ n) := by
  have hb := designBias_le hlam hmu hsupp
  have hv := designVariance_le hlam hsigma hmu
  have hd := effDim_le_min (n := n) hlam hmu hrank
  have hv2 : (sigmaSq / (N : ℝ)) * effDim lam mu ≤
      (sigmaSq / (N : ℝ)) * min (N : ℝ) ((4 : ℝ) ^ n) :=
    mul_le_mul_of_nonneg_left hd (div_nonneg hsigma (Nat.cast_nonneg N))
  linarith

/-- Proposition 5.2(3): Setting A target-mismatch two-sided triangle bound in any `L^2` space. -/
theorem settingA_target_mismatch {E : Type*} [SeminormedAddCommGroup E]
    (ghat f_train f_test : E) :
    |‖f_train - f_test‖ - ‖ghat - f_train‖| ≤ ‖ghat - f_test‖ ∧
      ‖ghat - f_test‖ ≤ ‖ghat - f_train‖ + ‖f_train - f_test‖ := by
  constructor
  · have h1 := abs_norm_sub_norm_le (f_train - f_test) (f_train - ghat)
    have hsub : (f_train - f_test) - (f_train - ghat) = ghat - f_test := by abel
    rw [hsub, norm_sub_rev f_train ghat] at h1
    exact h1
  · have htri := norm_sub_le_norm_sub_add_norm_sub ghat f_train f_test
    exact htri

/-- Proposition 5.2(4a): Exact likelihood-ratio second-moment factor identity
`(r √(2 - r²))⁻¹ = (1 - (r² - 1)²)^{-1/2}` for `0 < r < √2`. -/
theorem likelihood_ratio_factor_sq {r : ℝ} (hr0 : 0 < r) (hr2 : r ^ 2 < 2) :
    (1 / (r * Real.sqrt (2 - r ^ 2))) ^ 2 = 1 / (1 - (r ^ 2 - 1) ^ 2) := by
  have hsub : 0 < 2 - r ^ 2 := by linarith
  have hsq : Real.sqrt (2 - r ^ 2) ^ 2 = 2 - r ^ 2 := Real.sq_sqrt (le_of_lt hsub)
  have hne : r * Real.sqrt (2 - r ^ 2) ≠ 0 :=
    mul_ne_zero (ne_of_gt hr0) (ne_of_gt (Real.sqrt_pos.mpr hsub))
  have h1 : (1 / (r * Real.sqrt (2 - r ^ 2))) ^ 2 = 1 / (r ^ 2 * (2 - r ^ 2)) := by
    rw [div_pow, one_pow, mul_pow, hsq]
  rw [h1]
  congr 1
  ring

/-- Proposition 5.2(4b): Exact fourth-order remainder expansion for `(1 - δ²)^{-1}` around `δ = 0`:
`0 ≤ (1 - δ²)^{-1} - (1 + δ²) ≤ 2 δ⁴` whenever `δ² ≤ 1/2`. -/
theorem likelihood_ratio_fourth_order_bound {delta : ℝ} (hd : delta ^ 2 ≤ 1 / 2) :
    0 ≤ 1 / (1 - delta ^ 2) - (1 + delta ^ 2) ∧
      1 / (1 - delta ^ 2) - (1 + delta ^ 2) ≤ 2 * delta ^ 4 := by
  have hpos : 0 < 1 - delta ^ 2 := by linarith
  have hdiff : 1 / (1 - delta ^ 2) - (1 + delta ^ 2) = delta ^ 4 / (1 - delta ^ 2) := by
    field_simp [ne_of_gt hpos]
    ring
  rw [hdiff]
  refine ⟨div_nonneg (by positivity) (le_of_lt hpos), ?_⟩
  rw [div_le_iff₀ hpos]
  have hnn : 0 ≤ delta ^ 4 := by positivity
  nlinarith

private lemma abs_sin_le_abs_self (t : ℝ) : |Real.sin t| ≤ |t| := by
  have h_nonneg : ∀ u : ℝ, 0 ≤ u → |Real.sin u| ≤ u := by
    intro u hu
    rw [abs_le]
    refine ⟨?_, ?_⟩
    · by_cases hu1 : 1 ≤ u
      · linarith [Real.neg_one_le_sin u]
      · have hpi : u ≤ Real.pi := by linarith [Real.two_le_pi]
        linarith [Real.sin_nonneg_of_nonneg_of_le_pi hu hpi]
    · rcases eq_or_lt_of_le hu with rfl | hpos
      · simp
      · exact le_of_lt (Real.sin_lt hpos)
  rcases le_total 0 t with ht | ht
  · rw [abs_of_nonneg ht]
    exact h_nonneg t ht
  · have hnt : 0 ≤ -t := neg_nonneg.mpr ht
    rw [abs_of_nonpos ht, ← abs_neg, ← Real.sin_neg]
    exact h_nonneg (-t) hnt

private lemma abs_cos_sub_cos_le_abs (x y : ℝ) : |Real.cos x - Real.cos y| ≤ |x - y| := by
  rw [Real.cos_sub_cos, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hs1 : |Real.sin ((x + y) / 2)| ≤ 1 := Real.abs_sin_le_one _
  have hs2 : |Real.sin ((x - y) / 2)| ≤ |(x - y) / 2| := abs_sin_le_abs_self _
  have hhalf : |(x - y) / 2| = |x - y| / 2 := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  rw [hhalf] at hs2
  calc
    2 * |Real.sin ((x + y) / 2)| * |Real.sin ((x - y) / 2)|
        ≤ 2 * 1 * (|x - y| / 2) := by
      have h1 : 2 * |Real.sin ((x + y) / 2)| ≤ 2 * 1 := by linarith
      exact mul_le_mul h1 hs2 (abs_nonneg _) (by norm_num)
    _ = |x - y| := by ring

private lemma abs_cos_sq_sub_cos_sq_le (a b : ℝ) :
    |Real.cos a ^ 2 - Real.cos b ^ 2| ≤ |a - b| := by
  have hcos : Real.cos a ^ 2 - Real.cos b ^ 2 = (Real.cos (2 * a) - Real.cos (2 * b)) / 2 := by
    rw [Real.cos_two_mul, Real.cos_two_mul]
    ring
  rw [hcos, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  have hlip := abs_cos_sub_cos_le_abs (2 * a) (2 * b)
  have h2 : |2 * a - 2 * b| = 2 * |a - b| := by
    rw [← mul_sub, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
  linarith

private lemma abs_prod_sub_prod_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ)
    (ha : ∀ i ∈ s, 0 ≤ a i ∧ a i ≤ 1) (hb : ∀ i ∈ s, 0 ≤ b i ∧ b i ≤ 1) :
    |∏ i ∈ s, a i - ∏ i ∈ s, b i| ≤ ∑ i ∈ s, |a i - b i| := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert x s hx ih =>
    rw [Finset.prod_insert hx, Finset.prod_insert hx, Finset.sum_insert hx]
    have ha_x := ha x (Finset.mem_insert_self x s)
    have hb_x := hb x (Finset.mem_insert_self x s)
    have ha_s : ∀ i ∈ s, 0 ≤ a i ∧ a i ≤ 1 := fun i hi => ha i (Finset.mem_insert_of_mem hi)
    have hb_s : ∀ i ∈ s, 0 ≤ b i ∧ b i ≤ 1 := fun i hi => hb i (Finset.mem_insert_of_mem hi)
    have hprod_b : 0 ≤ ∏ i ∈ s, b i ∧ ∏ i ∈ s, b i ≤ 1 := by
      revert hb_s
      clear ih ha ha_x ha_s hx hb
      induction s using Finset.induction_on with
      | empty =>
        intro _
        simp
      | @insert y t hy iht =>
        intro hb_s
        rw [Finset.prod_insert hy]
        have hyb := hb_s y (Finset.mem_insert_self y t)
        have iht' := iht fun i hi => hb_s i (Finset.mem_insert_of_mem hi)
        exact ⟨mul_nonneg hyb.1 iht'.1, by nlinarith⟩
    have hprod_b0 : 0 ≤ ∏ i ∈ s, b i := hprod_b.1
    have hprod_b1 : ∏ i ∈ s, b i ≤ 1 := hprod_b.2
    have hdecomp :
        a x * ∏ i ∈ s, a i - b x * ∏ i ∈ s, b i =
          (a x - b x) * ∏ i ∈ s, b i + a x * (∏ i ∈ s, a i - ∏ i ∈ s, b i) := by ring
    rw [hdecomp]
    calc
      |(a x - b x) * ∏ i ∈ s, b i + a x * (∏ i ∈ s, a i - ∏ i ∈ s, b i)|
          ≤ |(a x - b x) * ∏ i ∈ s, b i| + |a x * (∏ i ∈ s, a i - ∏ i ∈ s, b i)| :=
        abs_add_le _ _
      _ = |a x - b x| * |∏ i ∈ s, b i| + |a x| * |∏ i ∈ s, a i - ∏ i ∈ s, b i| := by
        rw [abs_mul, abs_mul]
      _ ≤ |a x - b x| * 1 + 1 * (∑ i ∈ s, |a i - b i|) := by
        rw [abs_of_nonneg hprod_b0, abs_of_nonneg ha_x.1]
        have h1 : |a x - b x| * (∏ i ∈ s, b i) ≤ |a x - b x| * 1 :=
          mul_le_mul_of_nonneg_left hprod_b1 (abs_nonneg _)
        have h2 : a x * |∏ i ∈ s, a i - ∏ i ∈ s, b i| ≤ 1 * (∑ i ∈ s, |a i - b i|) :=
          mul_le_mul ha_x.2 (ih ha_s hb_s) (abs_nonneg _) zero_le_one
        linarith
      _ = |a x - b x| + ∑ i ∈ s, |a i - b i| := by ring

/-- Separable product IQP kernel `K_sep(x, u) = ∏_{j=1}^n cos²(α (x_j - u_j))`. -/
@[expose] noncomputable def sepKernel {n : ℕ} (α : ℝ) (x u : Fin n → ℝ) : ℝ :=
  ∏ j : Fin n, Real.cos (α * (x j - u j)) ^ 2

/-- Proposition 5.2(4c): Pointwise perturbation bound for `K_sep`:
`|K_sep(R z, u) - K_sep(z, u)| ≤ |α| ∑_j |r_j - 1| |z_j|`. -/
theorem sepKernel_perturb_bound {n : ℕ} (α : ℝ) (r z u : Fin n → ℝ) :
    |sepKernel α (fun j => r j * z j) u - sepKernel α z u| ≤
      |α| * ∑ j : Fin n, |r j - 1| * |z j| := by
  unfold sepKernel
  have h1 := abs_prod_sub_prod_le Finset.univ
    (fun j : Fin n => Real.cos (α * (r j * z j - u j)) ^ 2)
    (fun j : Fin n => Real.cos (α * (z j - u j)) ^ 2)
    (fun j _ => ⟨sq_nonneg _, Real.cos_sq_le_one _⟩)
    (fun j _ => ⟨sq_nonneg _, Real.cos_sq_le_one _⟩)
  have h2 :
      ∑ j : Fin n, |Real.cos (α * (r j * z j - u j)) ^ 2 - Real.cos (α * (z j - u j)) ^ 2| ≤
        ∑ j : Fin n, |α| * (|r j - 1| * |z j|) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have hlip := abs_cos_sq_sub_cos_sq_le (α * (r j * z j - u j)) (α * (z j - u j))
    have hdiff : α * (r j * z j - u j) - α * (z j - u j) = α * ((r j - 1) * z j) := by ring
    rw [hdiff, abs_mul, abs_mul] at hlip
    exact hlip
  rw [← Finset.mul_sum] at h2
  exact le_trans h1 h2

/-- Proposition 5.2(4d): Operator-norm Cauchy–Schwarz bound
`∑_{j=1}^n d_j ≤ n (max_j d_j^2)^{1/2}` for `d_j ≥ 0`. -/
theorem sum_le_n_mul_sqrt_sup {n : ℕ} (d : Fin n → ℝ) (hd : ∀ j, 0 ≤ d j)
    (M : ℝ) (hM : ∀ j, d j ^ 2 ≤ M) :
    ∑ j : Fin n, d j ≤ (n : ℝ) * Real.sqrt M := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hM0 : 0 ≤ M := le_trans (sq_nonneg (d ⟨0, hn⟩)) (hM ⟨0, hn⟩)
  have hterm : ∀ j : Fin n, d j ≤ Real.sqrt M := fun j => by
    rw [← Real.sqrt_sq (hd j)]
    exact Real.sqrt_le_sqrt (hM j)
  calc
    ∑ j : Fin n, d j ≤ ∑ _j : Fin n, Real.sqrt M := Finset.sum_le_sum fun j _ => hterm j
    _ = (n : ℝ) * Real.sqrt M := by simp

end IQPScaleExpansion
