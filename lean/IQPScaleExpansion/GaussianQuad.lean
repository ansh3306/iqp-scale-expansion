/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import Mathlib.Analysis.Matrix.Spectrum
public import Mathlib.Analysis.SpecialFunctions.Gaussian.FourierTransform
public import Mathlib.MeasureTheory.Integral.Pi
public import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Tactic

/-!
# Gaussian Quadratic-Phase Integral (Lemma A.2)

Formalizes `lem:gauss`:
1. One-dimensional complex-variance Gaussian integral (`gaussianReal_quad_phase_one_dim`):
   for `Z ~ gaussianReal 0 1`, `u, beta, omega in R`,
   `E[e^{-i(u Z + beta omega Z^2)}] =
   (1 + 2 i beta omega)^{-1/2} exp(- u^2 / (2 (1 + 2 i beta omega)))`.
2. Diagonal `n`-dimensional standard Gaussian integral (`stdGaussian_diag_quad_phase`):
   for `Z ~ stdGaussian (EuclideanSpace R (Fin n))`,
   `E[e^{-i(sum_k v_k Z_k + beta sum_k omega_k Z_k^2)}] =
      (prod_k (1 + 2 i beta omega_k)^{-1/2}) exp(- 1/2 sum_k v_k^2 / (1 + 2 i beta omega_k))`.
3. General symmetric `W in R^{n x n}` expectation (`stdGaussian_symm_quad_phase`):
   rotating by `hW.eigenvectorBasis` diagonalizes `W`, yielding
   `E[e^{-i(<v, Z> + beta <Z, W Z>)}] =
      (prod_k (1 + 2 i beta omega_k)^{-1/2}) exp(- 1/2 sum_k (Q^T v)_k^2 / (1 + 2 i beta omega_k))`
   where `omega_k = hW.eigenvalues k` and `(Q^T v)_k = <hW.eigenvectorBasis k, v>`.
4. Exact modulus identity (`stdGaussian_symm_quad_phase_norm`, eq. `gauss_modulus`):
   `||E[e^{-i(<v, Z> + beta <Z, W Z>)}]|| =
      (prod_k (1 + 4 beta^2 omega_k^2))^{-1/4}
      exp(- 1/2 sum_k (Q^T v)_k^2 / (1 + 4 beta^2 omega_k^2))`.
-/

public section

namespace IQPScaleExpansion

open MeasureTheory ProbabilityTheory Complex

private lemma zeta_ne_zero (β ω : ℝ) :
    (1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ) ≠ 0 := by
  intro h
  have hre := congrArg Complex.re h
  simp only [add_re, one_re, mul_re, re_ofNat, I_re, mul_zero, im_ofNat, I_im, mul_one,
    ofReal_re, ofReal_im, zero_mul, sub_self, add_zero, zero_re] at hre
  norm_num at hre

private lemma zeta_re_pos (β ω : ℝ) :
    0 < ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)).re := by
  simp only [add_re, one_re, mul_re, re_ofNat, I_re, mul_zero, im_ofNat, I_im, mul_one,
    ofReal_re, ofReal_im, zero_mul, sub_self, add_zero]
  exact zero_lt_one

private lemma b_quad_re_neg (β ω : ℝ) :
    (-(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ)).re < 0 := by
  simp only [sub_re, neg_re, div_ofNat_re, one_re, mul_re, I_re, ofReal_re, zero_mul,
    I_im, ofReal_im, mul_zero, sub_self]
  norm_num

private lemma two_pi_div_zeta_eq (β ω : ℝ) :
    (2 * (Real.pi : ℂ)) / ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)) =
      (Real.pi : ℂ) / (-(-(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ))) := by
  have hden : -(-(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ)) =
      ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)) / 2 := by ring
  rw [hden, div_div_eq_mul_div]
  ring

private lemma quad_exponent_simp (u β ω : ℝ) :
    -((-(Complex.I * (u : ℂ))) ^ 2 /
        (4 * (-(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ)))) =
      -((u : ℂ) ^ 2) / (2 * ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ))) := by
  have h1 : (-(Complex.I * (u : ℂ))) ^ 2 = -((u : ℂ) ^ 2) := by
    calc
      (-(Complex.I * (u : ℂ))) ^ 2 = Complex.I ^ 2 * (u : ℂ) ^ 2 := by ring
      _ = (-1) * (u : ℂ) ^ 2 := by rw [Complex.I_sq]
      _ = -((u : ℂ) ^ 2) := by ring
  have h2 : 4 * (-(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ)) =
      -(2 * ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ))) := by ring
  rw [h1, h2, neg_div_neg_eq, neg_div]

private lemma cpow_half_two_pi_mul (z : ℂ) (hz : 0 < z.re) :
    ((2 * (Real.pi : ℂ)) * z) ^ ((1 / 2 : ℂ)) =
      ((2 * (Real.pi : ℂ)) ^ ((1 / 2 : ℂ))) * (z ^ ((1 / 2 : ℂ))) := by
  have h2pi : (0 : ℝ) ≤ 2 * Real.pi := by positivity
  have hcast : ((2 * Real.pi : ℝ) : ℂ) = 2 * (Real.pi : ℂ) := by push_cast; rfl
  have hz_ne : z ≠ 0 := by
    intro h0
    rw [h0, zero_re] at hz
    exact lt_irrefl 0 hz
  have h2pi_ne : ((2 * Real.pi : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (by positivity)
  rw [← hcast,
    Complex.cpow_def_of_ne_zero (mul_ne_zero h2pi_ne hz_ne),
    Complex.cpow_def_of_ne_zero h2pi_ne,
    Complex.cpow_def_of_ne_zero hz_ne, ← Complex.exp_add]
  congr 1
  rw [Complex.log_mul h2pi_ne hz_ne]
  · ring
  · rw [Complex.arg_ofReal_of_nonneg h2pi, zero_add]
    exact ⟨by linarith [Complex.neg_pi_lt_arg z], Complex.arg_le_pi z⟩

private lemma one_div_sqrt_two_pi_mul_cpow (z : ℂ) (hz : 0 < z.re) :
    ((√(2 * Real.pi) : ℝ) : ℂ)⁻¹ * (((2 * (Real.pi : ℂ)) / z) ^ ((1 / 2 : ℂ))) =
      z ^ (-(1 / 2 : ℂ)) := by
  have h2pi_pos : (0 : ℝ) < 2 * Real.pi := by positivity
  have hz_ne : z ≠ 0 := by
    intro h0
    rw [h0, zero_re] at hz
    exact lt_irrefl 0 hz
  have hz_inv_re : 0 < z⁻¹.re := by
    rw [Complex.inv_re]
    exact div_pos hz (Complex.normSq_pos.mpr hz_ne)
  rw [div_eq_mul_inv, cpow_half_two_pi_mul z⁻¹ hz_inv_re]
  have hsqrt : (((2 * Real.pi : ℝ) : ℂ) ^ ((1 / 2 : ℂ))) = ((√(2 * Real.pi) : ℝ) : ℂ) := by
    rw [Real.sqrt_eq_rpow, Complex.ofReal_cpow (le_of_lt h2pi_pos)]
    norm_num
  have hcast : 2 * (Real.pi : ℂ) = ((2 * Real.pi : ℝ) : ℂ) := by push_cast; rfl
  have hsqrt_ne : ((√(2 * Real.pi) : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (ne_of_gt (Real.sqrt_pos.mpr h2pi_pos))
  rw [hcast, hsqrt, ← mul_assoc, inv_mul_cancel₀ hsqrt_ne, one_mul]
  rw [Complex.inv_cpow z (1 / 2 : ℂ) (fun harg => by
    have hlt := (Complex.arg_eq_pi_iff.mp harg).1
    linarith)]
  rw [Complex.cpow_neg]

/-- Lemma A.2 (1D step): For `Z ~ gaussianReal 0 1` and `u, beta, omega in R`,
`E[e^{-i(u Z + beta omega Z^2)}] =
   (1 + 2 i beta omega)^{-1/2} exp(- u^2 / (2 (1 + 2 i beta omega)))`. -/
theorem gaussianReal_quad_phase_one_dim (u β ω : ℝ) :
    ∫ x : ℝ,
      Complex.exp (-Complex.I * ((u : ℂ) * (x : ℂ) + (β : ℂ) * (ω : ℂ) * (x : ℂ) ^ 2))
      ∂(gaussianReal 0 1) =
    ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)) ^ (-(1 / 2 : ℂ)) *
      Complex.exp (-((u : ℂ) ^ 2) / (2 * ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)))) := by
  have hv : (1 : NNReal) ≠ 0 := one_ne_zero
  rw [integral_gaussianReal_eq_integral_smul hv]
  simp only [gaussianPDFReal, sub_zero, NNReal.coe_one, mul_one, Complex.real_smul,
    Complex.ofReal_mul, Complex.ofReal_inv, Complex.ofReal_exp, Complex.ofReal_div,
    Complex.ofReal_neg, Complex.ofReal_pow, Complex.ofReal_ofNat]
  have hmul_assoc :
      (fun x : ℝ =>
        ((√(2 * Real.pi) : ℝ) : ℂ)⁻¹ *
          Complex.exp (-((x : ℂ) ^ 2) / 2) *
          Complex.exp (-Complex.I * ((u : ℂ) * (x : ℂ) + (β : ℂ) * (ω : ℂ) * (x : ℂ) ^ 2))) =
      (fun x : ℝ =>
        ((√(2 * Real.pi) : ℝ) : ℂ)⁻¹ *
          (Complex.exp (-((x : ℂ) ^ 2) / 2) *
            Complex.exp (-Complex.I *
              ((u : ℂ) * (x : ℂ) + (β : ℂ) * (ω : ℂ) * (x : ℂ) ^ 2)))) := by
    funext x; ring
  rw [hmul_assoc, integral_const_mul]
  set b : ℂ := -(1 : ℂ) / 2 - Complex.I * (β : ℂ) * (ω : ℂ)
  set c : ℂ := -(Complex.I * (u : ℂ))
  have hb : b.re < 0 := b_quad_re_neg β ω
  have hint :
      ∫ x : ℝ,
        Complex.exp (-((x : ℂ) ^ 2) / 2) *
          Complex.exp (-Complex.I * ((u : ℂ) * (x : ℂ) + (β : ℂ) * (ω : ℂ) * (x : ℂ) ^ 2)) =
      ∫ x : ℝ, Complex.exp (b * (x : ℂ) ^ 2 + c * (x : ℂ) + 0) := by
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    change Complex.exp (-((x : ℂ) ^ 2) / 2) *
        Complex.exp (-Complex.I * ((u : ℂ) * (x : ℂ) + (β : ℂ) * (ω : ℂ) * (x : ℂ) ^ 2)) =
      Complex.exp (b * (x : ℂ) ^ 2 + c * (x : ℂ) + 0)
    rw [← Complex.exp_add]
    congr 1
    dsimp only [b, c]
    ring
  rw [hint, integral_cexp_quadratic hb c 0, zero_sub, quad_exponent_simp u β ω,
    ← two_pi_div_zeta_eq β ω, ← mul_assoc,
    one_div_sqrt_two_pi_mul_cpow _ (zeta_re_pos β ω)]

/-- Lemma A.2 (diagonal `n`-dimensional step): For `Z ~ stdGaussian (EuclideanSpace ℝ (Fin n))`,
`E[e^{-i(sum_k v_k Z_k + beta sum_k omega_k Z_k^2)}] =
   (prod_k (1 + 2 i beta omega_k)^{-1/2}) exp(- 1/2 sum_k v_k^2 / (1 + 2 i beta omega_k))`. -/
theorem stdGaussian_diag_quad_phase {n : ℕ} (v ω : Fin n → ℝ) (β : ℝ) :
    ∫ z : EuclideanSpace ℝ (Fin n),
      Complex.exp (-Complex.I *
        (∑ k : Fin n, (v k : ℂ) * (z.ofLp k : ℂ) +
          (β : ℂ) * ∑ k : Fin n, (ω k : ℂ) * (z.ofLp k : ℂ) ^ 2))
      ∂(stdGaussian (EuclideanSpace ℝ (Fin n))) =
    (∏ k : Fin n, ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω k : ℂ)) ^ (-(1 / 2 : ℂ))) *
      Complex.exp (-(1 / 2 : ℂ) *
        ∑ k : Fin n, (v k : ℂ) ^ 2 / ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω k : ℂ))) := by
  rw [← map_pi_eq_stdGaussian, integral_map (Measurable.aemeasurable (by fun_prop))
    (Measurable.aestronglyMeasurable (by fun_prop))]
  have hprod :
      (fun x : Fin n → ℝ =>
        Complex.exp (-Complex.I *
          (∑ k : Fin n, (v k : ℂ) * ((WithLp.toLp 2 x).ofLp k : ℂ) +
            (β : ℂ) * ∑ k : Fin n, (ω k : ℂ) * ((WithLp.toLp 2 x).ofLp k : ℂ) ^ 2))) =
      fun x : Fin n → ℝ =>
        ∏ k : Fin n,
          Complex.exp (-Complex.I *
            ((v k : ℂ) * (x k : ℂ) + (β : ℂ) * (ω k : ℂ) * (x k : ℂ) ^ 2)) := by
    funext x
    rw [← Complex.exp_sum]
    congr 1
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => by ring
  change (∫ x : Fin n → ℝ,
      Complex.exp (-Complex.I *
        (∑ k : Fin n, (v k : ℂ) * ((WithLp.toLp 2 x).ofLp k : ℂ) +
          (β : ℂ) * ∑ k : Fin n, (ω k : ℂ) * ((WithLp.toLp 2 x).ofLp k : ℂ) ^ 2))
      ∂(Measure.pi fun _ : Fin n => gaussianReal 0 1)) = _
  rw [hprod]
  let f : (k : Fin n) → ℝ → ℂ := fun k x =>
    Complex.exp (-Complex.I * ((v k : ℂ) * (x : ℂ) + (β : ℂ) * (ω k : ℂ) * (x : ℂ) ^ 2))
  have hint_prod :
      (∫ x : Fin n → ℝ, ∏ k : Fin n, f k (x k)
        ∂(Measure.pi fun _ : Fin n => gaussianReal 0 1)) =
      ∏ k : Fin n, ∫ x : ℝ, f k x ∂(gaussianReal 0 1) :=
    MeasureTheory.integral_fintype_prod_eq_prod f
  rw [hint_prod]
  dsimp only [f]
  simp_rw [gaussianReal_quad_phase_one_dim, Finset.prod_mul_distrib, ← Complex.exp_sum]
  congr 2
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [div_eq_mul_inv, mul_inv_rev]
  ring

/-- Lemma A.2 (general symmetric `W in R^{n x n}`): Using the spectral orthonormal eigenbasis
`b = hW.eigenvectorBasis` with eigenvalues `omega_k = hW.eigenvalues k` and rotated coordinates
`u_k = <b k, v>`,
`E[e^{-i(<v, Z> + beta <Z, W Z>)}] =
   (prod_k (1 + 2 i beta omega_k)^{-1/2})
   * exp(- 1/2 sum_k (Q^T v)_k^2 / (1 + 2 i beta omega_k))`. -/
theorem stdGaussian_symm_quad_phase {n : ℕ} {W : Matrix (Fin n) (Fin n) ℝ}
    (hW : W.IsHermitian) (v : EuclideanSpace ℝ (Fin n)) (β : ℝ) :
    let b := hW.eigenvectorBasis
    let ω := hW.eigenvalues
    let u : Fin n → ℝ := fun k => inner ℝ (b k) v
    ∫ z : EuclideanSpace ℝ (Fin n),
      Complex.exp (-Complex.I *
        ((inner ℝ v z : ℂ) + (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin W z) : ℂ)))
      ∂(stdGaussian (EuclideanSpace ℝ (Fin n))) =
    (∏ k : Fin n, ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω k : ℂ)) ^ (-(1 / 2 : ℂ))) *
      Complex.exp (-(1 / 2 : ℂ) *
        ∑ k : Fin n, (u k : ℂ) ^ 2 / ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω k : ℂ))) := by
  intro b ω u
  have heigen (k : Fin n) : Matrix.toEuclideanLin W (b k) = ω k • b k := by
    apply WithLp.ofLp_injective 2
    exact hW.mulVec_eigenvectorBasis k
  have hcoord (x : EuclideanSpace ℝ (Fin n)) (k : Fin n) :
      (b.repr (Matrix.toEuclideanLin W x)).ofLp k = ω k * (b.repr x).ofLp k := by
    have hsymm := Matrix.isSymmetric_toEuclideanLin_iff.mpr hW
    rw [b.repr_apply_apply, b.repr_apply_apply, ← hsymm (b k) x, heigen,
      real_inner_smul_left]
  calc
    _ = ∫ y : EuclideanSpace ℝ (Fin n),
          Complex.exp (-Complex.I *
            ((inner ℝ v (b.repr.symm y) : ℂ) + (β : ℂ) *
              (inner ℝ (b.repr.symm y) (Matrix.toEuclideanLin W (b.repr.symm y)) : ℂ)))
          ∂(stdGaussian (EuclideanSpace ℝ (Fin n))) := by
      conv_lhs => rw [← stdGaussian_map b.repr.symm]
      exact integral_map b.repr.symm.continuous.measurable.aemeasurable
        (Measurable.aestronglyMeasurable (by fun_prop))
    _ = ∫ y : EuclideanSpace ℝ (Fin n),
          Complex.exp (-Complex.I *
            (∑ k : Fin n, (u k : ℂ) * (y.ofLp k : ℂ) +
              (β : ℂ) * ∑ k : Fin n, (ω k : ℂ) * (y.ofLp k : ℂ) ^ 2))
          ∂(stdGaussian (EuclideanSpace ℝ (Fin n))) := by
      refine integral_congr_ae (ae_of_all _ fun y => ?_)
      have hlinear : inner ℝ v (b.repr.symm y) = ∑ k : Fin n, u k * y.ofLp k := by
        rw [← b.repr.inner_map_map, b.repr.apply_symm_apply,
          EuclideanSpace.inner_eq_star_dotProduct]
        simp only [star_trivial, dotProduct, OrthonormalBasis.repr_apply_apply, u, mul_comm]
      have hquadratic : inner ℝ (b.repr.symm y) (Matrix.toEuclideanLin W (b.repr.symm y)) =
          ∑ k : Fin n, ω k * (y.ofLp k) ^ 2 := by
        rw [← b.repr.inner_map_map, b.repr.apply_symm_apply,
          EuclideanSpace.inner_eq_star_dotProduct]
        simp only [star_trivial, dotProduct, hcoord, b.repr.apply_symm_apply]
        refine Finset.sum_congr rfl fun k _ => ?_
        ring
      dsimp only
      rw [hlinear, hquadratic]
      push_cast
      rfl
    _ = _ := stdGaussian_diag_quad_phase u ω β

private lemma norm_zeta_cpow_neg_half (β ω : ℝ) :
    ‖((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)) ^ (-(1 / 2 : ℂ))‖ =
      (1 + 4 * β ^ 2 * ω ^ 2) ^ (-(1 / 4 : ℝ)) := by
  set z : ℂ := (1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)
  have hz_ne : z ≠ 0 := zeta_ne_zero β ω
  rw [Complex.norm_cpow_of_ne_zero hz_ne]
  have hre : (-(1 / 2 : ℂ)).re = -(1 / 2 : ℝ) := by norm_num
  have him : (-(1 / 2 : ℂ)).im = 0 := by norm_num
  rw [hre, him, mul_zero, Real.exp_zero, div_one]
  have hnorm : ‖z‖ = (1 + 4 * β ^ 2 * ω ^ 2) ^ (1 / 2 : ℝ) := by
    rw [← Real.sqrt_eq_rpow, Complex.norm_def, Complex.normSq_apply]
    congr 1
    simp only [z, add_re, one_re, mul_re, re_ofNat, I_re, mul_zero, im_ofNat, I_im, mul_one,
      ofReal_re, ofReal_im, zero_mul, sub_self, add_zero, add_im, one_im, mul_im,
      zero_add]
    ring
  rw [hnorm, ← Real.rpow_mul (by positivity)]
  norm_num

private lemma re_sq_div_zeta (u β ω : ℝ) :
    ((u : ℂ) ^ 2 / ((1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ))).re =
      u ^ 2 / (1 + 4 * β ^ 2 * ω ^ 2) := by
  set z : ℂ := (1 : ℂ) + 2 * Complex.I * (β : ℂ) * (ω : ℂ)
  rw [← Complex.ofReal_pow, div_eq_mul_inv, Complex.re_ofReal_mul, Complex.inv_re]
  have hz_re : z.re = 1 := by
    simp only [z, add_re, one_re, mul_re, re_ofNat, I_re, mul_zero, im_ofNat, I_im, mul_one,
      ofReal_re, ofReal_im, zero_mul, sub_self, add_zero]
  have hz_nsq : Complex.normSq z = 1 + 4 * β ^ 2 * ω ^ 2 := by
    rw [Complex.normSq_apply]
    simp only [z, add_re, one_re, mul_re, re_ofNat, I_re, mul_zero, im_ofNat, I_im, mul_one,
      ofReal_re, ofReal_im, zero_mul, sub_self, add_zero, add_im, one_im, mul_im,
      zero_add]
    ring
  rw [hz_re, hz_nsq, div_eq_mul_inv, one_mul, ← div_eq_mul_inv]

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

/-- Lemma A.2 (modulus identity, eq. `gauss_modulus`):
`||E[e^{-i(<v, Z> + beta <Z, W Z>)}]|| =
   (prod_k (1 + 4 beta^2 omega_k^2))^{-1/4}
   * exp(- 1/2 sum_k (Q^T v)_k^2 / (1 + 4 beta^2 omega_k^2))`. -/
theorem stdGaussian_symm_quad_phase_norm {n : ℕ} {W : Matrix (Fin n) (Fin n) ℝ}
    (hW : W.IsHermitian) (v : EuclideanSpace ℝ (Fin n)) (β : ℝ) :
    let b := hW.eigenvectorBasis
    let ω := hW.eigenvalues
    let u : Fin n → ℝ := fun k => inner ℝ (b k) v
    ‖∫ z : EuclideanSpace ℝ (Fin n),
        Complex.exp (-Complex.I *
          ((inner ℝ v z : ℂ) + (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin W z) : ℂ)))
        ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))‖ =
      (∏ k : Fin n, (1 + 4 * β ^ 2 * (ω k) ^ 2)) ^ (-(1 / 4 : ℝ)) *
        Real.exp (-(1 / 2 : ℝ) *
          ∑ k : Fin n, (u k) ^ 2 / (1 + 4 * β ^ 2 * (ω k) ^ 2)) := by
  intro b ω u
  rw [stdGaussian_symm_quad_phase hW v β]
  dsimp only [b, ω, u]
  rw [norm_mul, norm_prod, Complex.norm_exp]
  congr 1
  · simp_rw [norm_zeta_cpow_neg_half]
    rw [finset_prod_rpow_nonneg _ _ (fun k _ => by positivity)]
  · have hhalf : (-(1 / 2 : ℂ)) = ((-(1 / 2 : ℝ) : ℝ) : ℂ) := by norm_num
    rw [hhalf, Complex.re_ofReal_mul]
    simp_rw [Complex.re_sum, re_sq_div_zeta]

end IQPScaleExpansion
