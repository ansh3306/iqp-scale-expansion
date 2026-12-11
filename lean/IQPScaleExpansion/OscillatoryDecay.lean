/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.GaussianQuad
public import IQPScaleExpansion.RankDetBound
public import Mathlib.Analysis.Complex.Circle
public import Mathlib.MeasureTheory.Function.ContinuousMapDense
public import Mathlib.Topology.ContinuousMap.StoneWeierstrass
import Mathlib.Tactic

/-!
# Oscillatory Integrals Against Gaussian-Integrable Functions (Lemma A.4)

Formalizes `lem:rl`:
For `g ∈ L^1(γ_n)`, `ξ ∈ ℝ^n`, and symmetric zero-diagonal `A ∈ ℝ^{n × n}` with `(ξ, A) ≠ (0, 0)`,
and every `β > 0`,
`E[g(Z) exp(-i <Σ^{1/2} ξ, Z> - i β <Z, Σ^{1/2} A Σ^{1/2} Z>)] → 0` as `λ_min(Σ) → ∞`.

Key components:
1. `oscillatory_character_norm`: Exact modulus of the expectation against any Fourier
   character `z ↦ exp(i <η, z>)` via `stdGaussian_symm_quad_phase_norm` at `v - η`.
2. `oscillatory_character_tendsto_zero`: Decay to `0` for every character `z ↦ exp(i <η, z>)`
   as `λ_min → ∞` under either `A ≠ 0` (via `lem_sv_det_bound`) or `A = 0, ξ ≠ 0`.
3. `oscillatory_tendsto_zero_of_l1_approx`: `L^1(γ_n)` approximation transfer for unit-modulus
   oscillatory kernels.
4. `lem_rl`: Torus Stone-Weierstrass density of trigonometric polynomials in `L^1(γ_n)`
   and full proof of Lemma A.4 (`lem:rl`).
-/

public section

namespace IQPScaleExpansion

open MeasureTheory ProbabilityTheory Complex Filter Topology

private lemma hermitian_zero_eigenvalues {n : ℕ}
    (h0 : (0 : Matrix (Fin n) (Fin n) ℝ).IsHermitian) (k : Fin n) :
    h0.eigenvalues k = 0 := by
  have hmv := h0.mulVec_eigenvectorBasis k
  rw [Matrix.zero_mulVec] at hmv
  have hnorm : ‖(h0.eigenvectorBasis k : EuclideanSpace ℝ (Fin n))‖ = 1 :=
    h0.eigenvectorBasis.orthonormal.1 k
  have hne : (⇑(h0.eigenvectorBasis k) : Fin n → ℝ) ≠ 0 := by
    intro hz
    have hvec : (h0.eigenvectorBasis k : EuclideanSpace ℝ (Fin n)) = 0 := by
      ext i
      exact congrFun hz i
    rw [hvec, norm_zero] at hnorm
    norm_num at hnorm
  exact (smul_eq_zero.mp hmv.symm).resolve_right hne

/-- Exact modulus of `E[exp(i <η, Z>) exp(-i (<v, Z> + β <Z, W Z>))]` under `Z ~ γ_n`. -/
theorem oscillatory_character_norm {n : ℕ} {W : Matrix (Fin n) (Fin n) ℝ}
    (hW : W.IsHermitian) (v η : EuclideanSpace ℝ (Fin n)) (β : ℝ) :
    let b := hW.eigenvectorBasis
    let ω := hW.eigenvalues
    ‖∫ z : EuclideanSpace ℝ (Fin n),
        Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
          Complex.exp (-Complex.I *
            ((inner ℝ v z : ℂ) + (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin W z) : ℂ)))
        ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))‖ =
      (∏ k : Fin n, (1 + 4 * β ^ 2 * (ω k) ^ 2)) ^ (-(1 / 4 : ℝ)) *
        Real.exp (-(1 / 2 : ℝ) *
          ∑ k : Fin n, (inner ℝ (b k) (v - η)) ^ 2 / (1 + 4 * β ^ 2 * (ω k) ^ 2)) := by
  intro b ω
  have hintegrand :
      (fun z : EuclideanSpace ℝ (Fin n) =>
        Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
          Complex.exp (-Complex.I *
            ((inner ℝ v z : ℂ) + (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin W z) : ℂ)))) =
      (fun z : EuclideanSpace ℝ (Fin n) =>
        Complex.exp (-Complex.I *
          ((inner ℝ (v - η) z : ℂ) +
            (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin W z) : ℂ)))) := by
    funext z
    rw [← Complex.exp_add, inner_sub_left]
    congr 1
    push_cast
    ring
  rw [hintegrand, stdGaussian_symm_quad_phase_norm hW (v - η) β]

/-- Decay to `0` for every Fourier character `z ↦ exp(i <η, z>)` as `lam_min → ∞`,
under either `A ≠ 0` (using `lem_sv_det_bound`) or `A = 0, ξ ≠ 0` (using `‖v‖ → ∞`). -/
theorem oscillatory_character_tendsto_zero {n : ℕ}
    {A_Z : Matrix (Fin n) (Fin n) ℤ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hmap : A = A_Z.map (Int.cast : ℤ → ℝ))
    (hA : A.IsHermitian) (hdiag : ∀ i : Fin n, A i i = 0)
    (ξ : EuclideanSpace ℝ (Fin n)) (hne : ξ ≠ 0 ∨ A ≠ 0)
    {β : ℝ} (hβ : 0 < β) (η : EuclideanSpace ℝ (Fin n))
    {ι : Type*} {l : Filter ι}
    (W : ι → Matrix (Fin n) (Fin n) ℝ)
    (hW : ∀ m, (W m).IsHermitian)
    (v : ι → EuclideanSpace ℝ (Fin n))
    (lam_min : ι → ℝ)
    (_hlam_nonneg : ∀ m, 0 ≤ lam_min m)
    (hlam_top : Tendsto lam_min l atTop)
    (hW_zero : A = 0 → ∀ m, W m = 0)
    (hcomp : A ≠ 0 → ∀ m,
      ∏ i : Fin n, (1 + 4 * β ^ 2 * (lam_min m) ^ 2 * (hA.eigenvalues i) ^ 2) ≤
        ∏ i : Fin n, (1 + 4 * β ^ 2 * ((hW m).eigenvalues i) ^ 2))
    (hv_norm : ∀ m, Real.sqrt (lam_min m) * ‖ξ‖ ≤ ‖v m‖) :
    Tendsto (fun m =>
      ∫ z : EuclideanSpace ℝ (Fin n),
        Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
          Complex.exp (-Complex.I *
            ((inner ℝ (v m) z : ℂ) +
              (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
        ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))) l (𝓝 0) := by
  rw [tendsto_zero_iff_norm_tendsto_zero]
  by_cases hA_zero : A = 0
  · have hξ : ξ ≠ 0 := hne.resolve_right (not_not.mpr hA_zero)
    have hξ_pos : 0 < ‖ξ‖ := norm_pos_iff.mpr hξ
    have h_eq : ∀ m,
        ‖∫ z : EuclideanSpace ℝ (Fin n),
          Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
            Complex.exp (-Complex.I *
              ((inner ℝ (v m) z : ℂ) +
                (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
          ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))‖ =
        Real.exp (-(1 / 2 : ℝ) * ‖v m - η‖ ^ 2) := by
      intro m
      rw [oscillatory_character_norm (hW m) (v m) η β]
      have hWm0 : W m = 0 := hW_zero hA_zero m
      have heig0 : ∀ k : Fin n, (hW m).eigenvalues k = 0 := by
        intro k
        have hW0' : (0 : Matrix (Fin n) (Fin n) ℝ).IsHermitian := Matrix.isHermitian_zero
        have heq_eig : (hW m).eigenvalues = hW0'.eigenvalues :=
          ((hW m).eigenvalues_eq_eigenvalues_iff hW0').mpr (by rw [hWm0])
        rw [heq_eig]
        exact hermitian_zero_eigenvalues hW0' k
      simp_rw [heig0]
      simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero,
        add_zero, Finset.prod_const_one, Real.one_rpow, one_mul, div_one]
      congr 2
      have hparseval :
          ∑ k : Fin n, (inner ℝ ((hW m).eigenvectorBasis k) (v m - η)) ^ 2 =
            ‖v m - η‖ ^ 2 := by
        have hnorm_repr :
            ‖(hW m).eigenvectorBasis.repr (v m - η)‖ ^ 2 = ‖v m - η‖ ^ 2 := by
          rw [LinearIsometryEquiv.norm_map]
        rw [← hnorm_repr, EuclideanSpace.norm_sq_eq]
        refine Finset.sum_congr rfl fun k _ => ?_
        have hk : ((hW m).eigenvectorBasis.repr (v m - η)).ofLp k =
            inner ℝ ((hW m).eigenvectorBasis k) (v m - η) := by
          simp only [OrthonormalBasis.repr_apply_apply]
        rw [hk, Real.norm_eq_abs, sq_abs]
      rw [hparseval]
    simp_rw [h_eq]
    have h_sqrt_top : Tendsto (fun m => Real.sqrt (lam_min m) * ‖ξ‖ - ‖η‖) l atTop :=
      Tendsto.atTop_add
        ((Real.tendsto_sqrt_atTop.comp hlam_top).atTop_mul_const hξ_pos)
        tendsto_const_nhds
    have h_vsub_top : Tendsto (fun m => ‖v m - η‖) l atTop := by
      refine tendsto_atTop_mono (fun m => ?_) h_sqrt_top
      have h1 : ‖v m‖ - ‖η‖ ≤ ‖v m - η‖ := norm_sub_norm_le (v m) η
      linarith [hv_norm m]
    have h_sq_top : Tendsto (fun m => ‖v m - η‖ ^ 2) l atTop :=
      (tendsto_pow_atTop (by norm_num)).comp h_vsub_top
    have h_neg_bot : Tendsto (fun m => -(1 / 2 : ℝ) * ‖v m - η‖ ^ 2) l atBot :=
      (Tendsto.const_mul_atTop_of_neg (by norm_num) tendsto_id).comp h_sq_top
    exact Real.tendsto_exp_atBot.comp h_neg_bot
  · have h_bound : ∀ m,
        ‖∫ z : EuclideanSpace ℝ (Fin n),
          Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
            Complex.exp (-Complex.I *
              ((inner ℝ (v m) z : ℂ) +
                (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
          ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))‖ ≤
        (1 + 4 * β ^ 2 * (lam_min m) ^ 2) ^ (-(1 / 2 : ℝ)) := by
      intro m
      rw [oscillatory_character_norm (hW m) (v m) η β]
      have hexp_le1 :
          Real.exp (-(1 / 2 : ℝ) *
            ∑ k : Fin n,
              (inner ℝ ((hW m).eigenvectorBasis k) (v m - η)) ^ 2 /
                (1 + 4 * β ^ 2 * ((hW m).eigenvalues k) ^ 2)) ≤ 1 := by
        rw [Real.exp_le_one_iff]
        have hsum_nonneg : 0 ≤ ∑ k : Fin n,
            (inner ℝ ((hW m).eigenvectorBasis k) (v m - η)) ^ 2 /
              (1 + 4 * β ^ 2 * ((hW m).eigenvalues k) ^ 2) :=
          Finset.sum_nonneg fun k _ => div_nonneg (sq_nonneg _) (by positivity)
        linarith
      have hdet_nonneg :
          0 ≤ (∏ k : Fin n, (1 + 4 * β ^ 2 * ((hW m).eigenvalues k) ^ 2)) ^ (-(1 / 4 : ℝ)) :=
        Real.rpow_nonneg (Finset.prod_nonneg fun k _ => by positivity) _
      have hdet_le :=
        lem_sv_det_bound hmap hA hA_zero hdiag (hW m) (hcomp hA_zero m)
      have hdet_half :
          (∏ k : Fin n, (1 + 4 * β ^ 2 * ((hW m).eigenvalues k) ^ 2)) ^ (-(1 / 4 : ℝ)) ≤
            (1 + 4 * β ^ 2 * (lam_min m) ^ 2) ^ (-(1 / 2 : ℝ)) :=
        le_trans hdet_le.1 hdet_le.2
      nlinarith
    have h_nonneg : ∀ m, 0 ≤
        ‖∫ z : EuclideanSpace ℝ (Fin n),
          Complex.exp (Complex.I * (inner ℝ η z : ℂ)) *
            Complex.exp (-Complex.I *
              ((inner ℝ (v m) z : ℂ) +
                (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
          ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))‖ := fun _ => norm_nonneg _
    have h_den_top : Tendsto (fun m => 1 + 4 * β ^ 2 * (lam_min m) ^ 2) l atTop := by
      have hsq : Tendsto (fun m => (lam_min m) ^ 2) l atTop :=
        (tendsto_pow_atTop (by norm_num)).comp hlam_top
      have hmul : Tendsto (fun m => 4 * β ^ 2 * (lam_min m) ^ 2) l atTop :=
        Tendsto.const_mul_atTop (by positivity) hsq
      exact tendsto_atTop_add_const_left l 1 hmul
    have h_rhs_zero :
        Tendsto (fun m => (1 + 4 * β ^ 2 * (lam_min m) ^ 2) ^ (-(1 / 2 : ℝ))) l (𝓝 0) :=
      (tendsto_rpow_neg_atTop (by norm_num)).comp h_den_top
    exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds h_rhs_zero h_nonneg h_bound

/-- `L^1(μ)` approximation transfer for unit-modulus oscillatory kernels:
if `‖φ m z‖ ≤ 1` and `∫ f z * φ m z ∂μ → 0` for every `f` in an `L^1`-approximating family,
then `∫ g z * φ m z ∂μ → 0` for every `g ∈ L^1(μ)`. -/
theorem oscillatory_tendsto_zero_of_l1_approx {α ι : Type*} [MeasurableSpace α]
    {μ : Measure α} {l : Filter ι} [NeBot l]
    {φ : ι → α → ℂ} (hφ_meas : ∀ m, AEStronglyMeasurable (φ m) μ)
    (hφ_bound : ∀ m z, ‖φ m z‖ ≤ 1)
    {g : α → ℂ} (hg : Integrable g μ)
    (happrox : ∀ ε : ℝ, 0 < ε → ∃ f : α → ℂ,
      Integrable f μ ∧
      (∫ z, ‖g z - f z‖ ∂μ ≤ ε) ∧
      Tendsto (fun m => ∫ z, f z * φ m z ∂μ) l (𝓝 0)) :
    Tendsto (fun m => ∫ z, g z * φ m z ∂μ) l (𝓝 0) := by
  rw [Metric.tendsto_nhds]
  intro ε hε
  obtain ⟨f, hf_int, hf_dist, hf_lim⟩ := happrox (ε / 3) (by linarith)
  rw [Metric.tendsto_nhds] at hf_lim
  filter_upwards [hf_lim (ε / 3) (by linarith)] with m hm
  rw [dist_zero_right] at hm ⊢
  have hgφ : Integrable (fun z => g z * φ m z) μ :=
    (hg.bdd_mul (hφ_meas m) (ae_of_all _ fun z => hφ_bound m z)).congr
      (ae_of_all _ fun z => mul_comm _ _)
  have hfφ : Integrable (fun z => f z * φ m z) μ :=
    (hf_int.bdd_mul (hφ_meas m) (ae_of_all _ fun z => hφ_bound m z)).congr
      (ae_of_all _ fun z => mul_comm _ _)
  have hsub_eq :
      (∫ z, g z * φ m z ∂μ) - (∫ z, f z * φ m z ∂μ) =
        ∫ z, (g z - f z) * φ m z ∂μ := by
    rw [← integral_sub hgφ hfφ]
    refine integral_congr_ae (ae_of_all _ fun z => by ring)
  have hnorm_sub : ‖(∫ z, g z * φ m z ∂μ) - (∫ z, f z * φ m z ∂μ)‖ ≤ ε / 3 := by
    rw [hsub_eq]
    calc
      ‖∫ z, (g z - f z) * φ m z ∂μ‖
          ≤ ∫ z, ‖(g z - f z) * φ m z‖ ∂μ := norm_integral_le_integral_norm _
      _ ≤ ∫ z, ‖g z - f z‖ ∂μ := by
          refine integral_mono_of_nonneg (ae_of_all _ fun _ => norm_nonneg _)
            (hg.sub hf_int).norm (ae_of_all _ fun z => ?_)
          dsimp only
          rw [norm_mul]
          exact mul_le_of_le_one_right (norm_nonneg _) (hφ_bound m z)
      _ ≤ ε / 3 := hf_dist
  have htri :
      ‖∫ z, g z * φ m z ∂μ‖ ≤
        ‖(∫ z, g z * φ m z ∂μ) - (∫ z, f z * φ m z ∂μ)‖ + ‖∫ z, f z * φ m z ∂μ‖ := by
    calc
      ‖∫ z, g z * φ m z ∂μ‖ =
          ‖((∫ z, g z * φ m z ∂μ) - (∫ z, f z * φ m z ∂μ)) + (∫ z, f z * φ m z ∂μ)‖ := by
        congr 1
        ring
      _ ≤ ‖(∫ z, g z * φ m z ∂μ) - (∫ z, f z * φ m z ∂μ)‖ + ‖∫ z, f z * φ m z ∂μ‖ :=
        norm_add_le _ _
  linarith

private noncomputable def torusTrigSubalgebra (n : ℕ) :
    StarSubalgebra ℂ C(Fin n → Circle, ℂ) where
  carrier := {f : C(Fin n → Circle, ℂ) | ∃ (s : Finset (Fin n → ℤ)) (c : (Fin n → ℤ) → ℂ),
    ∀ w : Fin n → Circle, f w = ∑ k ∈ s, c k * ∏ j : Fin n, ((w j : ℂ) ^ (k j))}
  mul_mem' := by
    rintro _ _ ⟨s₁, c₁, hf₁⟩ ⟨s₂, c₂, hf₂⟩
    classical
    let addFn : (Fin n → ℤ) × (Fin n → ℤ) → (Fin n → ℤ) := fun p => p.1 + p.2
    let s_sum : Finset (Fin n → ℤ) := (s₁ ×ˢ s₂).image addFn
    refine ⟨s_sum, fun k =>
      ∑ p ∈ s₁ ×ˢ s₂ with addFn p = k, c₁ p.1 * c₂ p.2, fun w => ?_⟩
    rw [ContinuousMap.mul_apply, hf₁ w, hf₂ w, Finset.sum_mul]
    have hterm : ∀ k₁ ∈ s₁, ∀ k₂ ∈ s₂,
        c₁ k₁ * (∏ j : Fin n, (w j : ℂ) ^ (k₁ j)) *
        (c₂ k₂ * (∏ j : Fin n, (w j : ℂ) ^ (k₂ j))) =
        (c₁ k₁ * c₂ k₂) * ∏ j : Fin n, (w j : ℂ) ^ ((k₁ + k₂) j) := by
      intro k₁ _ k₂ _
      calc
        c₁ k₁ * (∏ j : Fin n, (w j : ℂ) ^ (k₁ j)) *
          (c₂ k₂ * (∏ j : Fin n, (w j : ℂ) ^ (k₂ j)))
            = (c₁ k₁ * c₂ k₂) *
              ((∏ j : Fin n, (w j : ℂ) ^ (k₁ j)) *
                (∏ j : Fin n, (w j : ℂ) ^ (k₂ j))) := by ring
        _ = (c₁ k₁ * c₂ k₂) * ∏ j : Fin n, (w j : ℂ) ^ ((k₁ + k₂) j) := by
            rw [← Finset.prod_mul_distrib]
            congr 1
            refine Finset.prod_congr rfl fun j _ => ?_
            exact (zpow_add₀ (Circle.coe_ne_zero (w j)) (k₁ j) (k₂ j)).symm
    have hrow : ∀ k₁ ∈ s₁,
        (c₁ k₁ * ∏ j : Fin n, (w j : ℂ) ^ (k₁ j)) *
        (∑ k₂ ∈ s₂, c₂ k₂ * ∏ j : Fin n, (w j : ℂ) ^ (k₂ j)) =
        ∑ k₂ ∈ s₂, (c₁ k₁ * c₂ k₂) * ∏ j : Fin n, (w j : ℂ) ^ ((k₁ + k₂) j) := by
      intro k₁ hk₁
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun k₂ hk₂ => hterm k₁ hk₁ k₂ hk₂
    rw [Finset.sum_congr rfl hrow, ← Finset.sum_product']
    symm
    calc
      ∑ k ∈ s_sum, (∑ p ∈ s₁ ×ˢ s₂ with addFn p = k, c₁ p.1 * c₂ p.2) *
          ∏ j : Fin n, (w j : ℂ) ^ (k j)
        = ∑ k ∈ s_sum, ∑ p ∈ s₁ ×ˢ s₂ with addFn p = k,
            (c₁ p.1 * c₂ p.2) * ∏ j : Fin n, (w j : ℂ) ^ (addFn p j) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun p hp => ?_
          have hpk : addFn p = k := (Finset.mem_filter.mp hp).2
          rw [hpk]
      _ = ∑ p ∈ s₁ ×ˢ s₂,
            (c₁ p.1 * c₂ p.2) * ∏ j : Fin n, (w j : ℂ) ^ (addFn p j) := by
          exact Finset.sum_fiberwise_of_maps_to
            (fun p hp => Finset.mem_image_of_mem addFn hp) _
  one_mem' := by
    refine ⟨{0}, fun _ => 1, fun w => ?_⟩
    simp
  add_mem' := by
    rintro _ _ ⟨s₁, c₁, hf₁⟩ ⟨s₂, c₂, hf₂⟩
    classical
    refine ⟨s₁ ∪ s₂, fun k => (if k ∈ s₁ then c₁ k else 0) + (if k ∈ s₂ then c₂ k else 0),
      fun w => ?_⟩
    rw [ContinuousMap.add_apply, hf₁ w, hf₂ w]
    symm
    calc
      ∑ k ∈ s₁ ∪ s₂,
          ((if k ∈ s₁ then c₁ k else 0) + (if k ∈ s₂ then c₂ k else 0)) *
            ∏ j : Fin n, (w j : ℂ) ^ (k j)
        = (∑ k ∈ s₁ ∪ s₂, if k ∈ s₁ then
            c₁ k * ∏ j : Fin n, (w j : ℂ) ^ (k j) else 0) +
          (∑ k ∈ s₁ ∪ s₂, if k ∈ s₂ then
            c₂ k * ∏ j : Fin n, (w j : ℂ) ^ (k j) else 0) := by
          rw [← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun k _ => ?_
          split_ifs <;> ring
      _ = (∑ k ∈ (s₁ ∪ s₂) ∩ s₁, c₁ k * ∏ j : Fin n, (w j : ℂ) ^ (k j)) +
          (∑ k ∈ (s₁ ∪ s₂) ∩ s₂, c₂ k * ∏ j : Fin n, (w j : ℂ) ^ (k j)) := by
          rw [Finset.sum_ite_mem, Finset.sum_ite_mem]
      _ = (∑ k ∈ s₁, c₁ k * ∏ j : Fin n, (w j : ℂ) ^ (k j)) +
          (∑ k ∈ s₂, c₂ k * ∏ j : Fin n, (w j : ℂ) ^ (k j)) := by
          rw [Finset.union_inter_cancel_left, Finset.union_inter_cancel_right]
  zero_mem' := ⟨∅, fun _ => 0, fun _ => by simp⟩
  algebraMap_mem' r := by
    refine ⟨{0}, fun _ => algebraMap ℂ ℂ r, fun w => ?_⟩
    simp
  star_mem' := by
    rintro _ ⟨s, c, hf⟩
    classical
    refine ⟨s.image Neg.neg, fun k => star (c (-k)), fun w => ?_⟩
    rw [ContinuousMap.star_apply, hf w, star_sum, Finset.sum_image]
    · refine Finset.sum_congr rfl fun k _ => ?_
      dsimp only
      rw [neg_neg, star_mul', Complex.star_def, map_prod]
      congr 1
      refine Finset.prod_congr rfl fun j _ => ?_
      have hconj : starRingEnd ℂ (w j : ℂ) = (w j : ℂ)⁻¹ := by
        rw [Complex.inv_def]
        have hnsq : Complex.normSq (w j : ℂ) = 1 := by
          rw [← Complex.sq_norm, Circle.norm_coe]
          norm_num
        rw [hnsq]
        simp
      rw [map_zpow₀, hconj]
      simp only [Pi.neg_apply, inv_zpow, zpow_neg]
    · intro a _ b _ hab
      exact neg_inj.mp hab

private lemma torusTrigSubalgebra_separatesPoints (n : ℕ) :
    (torusTrigSubalgebra n).SeparatesPoints := by
  intro w₁ w₂ hne
  have hex : ∃ j : Fin n, w₁ j ≠ w₂ j := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  obtain ⟨j, hj⟩ := hex
  let f : C(Fin n → Circle, ℂ) :=
    ⟨fun w => (w j : ℂ), continuous_subtype_val.comp (continuous_apply j)⟩
  have hf_mem : f ∈ torusTrigSubalgebra n := by
    refine ⟨{Pi.single j 1}, fun _ => 1, fun w => ?_⟩
    simp [f, Pi.single_apply]
  refine ⟨f, ⟨f, hf_mem, rfl⟩, ?_⟩
  intro heq
  exact hj (Subtype.ext heq)

private lemma integrable_finset_sum_aux {α ι : Type*} [MeasurableSpace α] {μ : Measure α}
    (s : Finset ι) (f : ι → α → ℂ) (hf : ∀ i ∈ s, Integrable (f i) μ) :
    Integrable (fun z => ∑ i ∈ s, f i z) μ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    have hfun : (fun z => ∑ i ∈ insert a t, f i z) = fun z => f a z + ∑ i ∈ t, f i z := by
      funext z
      exact Finset.sum_insert ha
    rw [hfun]
    exact (hf a (Finset.mem_insert_self a t)).add
      (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

private lemma integral_finset_sum_aux {α ι : Type*} [MeasurableSpace α] {μ : Measure α}
    (s : Finset ι) (f : ι → α → ℂ) (hf : ∀ i ∈ s, Integrable (f i) μ) :
    ∫ z, (∑ i ∈ s, f i z) ∂μ = ∑ i ∈ s, ∫ z, f i z ∂μ := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | @insert a t ha ih =>
    have hfun : (fun z => ∑ i ∈ insert a t, f i z) = fun z => f a z + ∑ i ∈ t, f i z := by
      funext z
      exact Finset.sum_insert ha
    rw [hfun, integral_add (hf a (Finset.mem_insert_self a t))
      (integrable_finset_sum_aux t f fun i hi => hf i (Finset.mem_insert_of_mem hi)),
      ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)), Finset.sum_insert ha]

private lemma tendsto_finset_sum_zero_aux {ι κ : Type*} {l : Filter ι}
    (s : Finset κ) (f : κ → ι → ℂ) (hf : ∀ k ∈ s, Tendsto (f k) l (𝓝 0)) :
    Tendsto (fun m => ∑ k ∈ s, f k m) l (𝓝 0) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using tendsto_const_nhds
  | @insert a t ha ih =>
    have hfun : (fun m => ∑ k ∈ insert a t, f k m) = fun m => f a m + ∑ k ∈ t, f k m := by
      funext m
      exact Finset.sum_insert ha
    rw [hfun]
    simpa using (hf a (Finset.mem_insert_self a t)).add
      (ih fun k hk => hf k (Finset.mem_insert_of_mem hk))

/-- Lemma A.4 (`lem:rl`): For `g ∈ L^1(γ_n)`, `ξ ∈ ℝ^n`, and symmetric zero-diagonal `A`
with `(ξ, A) ≠ (0, 0)`, and every `β > 0`,
`E[g(Z) exp(-i <Σ^{1/2} ξ, Z> - i β <Z, Σ^{1/2} A Σ^{1/2} Z>)] → 0` as `λ_min(Σ) → ∞`. -/
theorem lem_rl {n : ℕ}
    {A_Z : Matrix (Fin n) (Fin n) ℤ} {A : Matrix (Fin n) (Fin n) ℝ}
    (hmap : A = A_Z.map (Int.cast : ℤ → ℝ))
    (hA : A.IsHermitian) (hdiag : ∀ i : Fin n, A i i = 0)
    (ξ : EuclideanSpace ℝ (Fin n)) (hne : ξ ≠ 0 ∨ A ≠ 0)
    {β : ℝ} (hβ : 0 < β)
    {g : EuclideanSpace ℝ (Fin n) → ℂ}
    (hg : Integrable g (stdGaussian (EuclideanSpace ℝ (Fin n))))
    {ι : Type*} {l : Filter ι} [NeBot l]
    (W : ι → Matrix (Fin n) (Fin n) ℝ)
    (hW : ∀ m, (W m).IsHermitian)
    (v : ι → EuclideanSpace ℝ (Fin n))
    (lam_min : ι → ℝ)
    (_hlam_nonneg : ∀ m, 0 ≤ lam_min m)
    (hlam_top : Tendsto lam_min l atTop)
    (hW_zero : A = 0 → ∀ m, W m = 0)
    (hcomp : A ≠ 0 → ∀ m,
      ∏ i : Fin n, (1 + 4 * β ^ 2 * (lam_min m) ^ 2 * (hA.eigenvalues i) ^ 2) ≤
        ∏ i : Fin n, (1 + 4 * β ^ 2 * ((hW m).eigenvalues i) ^ 2))
    (hv_norm : ∀ m, Real.sqrt (lam_min m) * ‖ξ‖ ≤ ‖v m‖) :
    Tendsto (fun m =>
      ∫ z : EuclideanSpace ℝ (Fin n),
        g z * Complex.exp (-Complex.I *
          ((inner ℝ (v m) z : ℂ) +
            (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
        ∂(stdGaussian (EuclideanSpace ℝ (Fin n)))) l (𝓝 0) := by
  let γ := stdGaussian (EuclideanSpace ℝ (Fin n))
  let φ : ι → EuclideanSpace ℝ (Fin n) → ℂ := fun m z =>
    Complex.exp (-Complex.I *
      ((inner ℝ (v m) z : ℂ) +
        (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ)))
  have hφ_meas : ∀ m, AEStronglyMeasurable (φ m) γ := fun _ =>
    Measurable.aestronglyMeasurable (by fun_prop)
  have hφ_bound : ∀ m z, ‖φ m z‖ ≤ 1 := by
    intro m z
    dsimp only [φ]
    rw [Complex.norm_exp]
    have hre : (-Complex.I * ((inner ℝ (v m) z : ℂ) +
        (β : ℂ) * (inner ℝ z (Matrix.toEuclideanLin (W m) z) : ℂ))).re = 0 := by
      simp [add_re, mul_re, I_re, I_im, ofReal_re, ofReal_im]
    rw [hre, Real.exp_zero]
  refine oscillatory_tendsto_zero_of_l1_approx hφ_meas hφ_bound hg fun ε hε => ?_
  obtain ⟨h, hh_supp, hh_dist, hh_cont, hh_int⟩ :=
    hg.exists_hasCompactSupport_integral_sub_le (by linarith : 0 < ε / 2)
  obtain ⟨M, hM_pos, hM_bound⟩ : ∃ M : ℝ, 0 < M ∧ ∀ z, ‖h z‖ ≤ M := by
    obtain ⟨C, hC⟩ := hh_cont.bounded_above_of_compact_support hh_supp
    refine ⟨max C 1, by positivity, fun z => ?_⟩
    exact le_trans (hC z) (le_max_left C 1)
  let box : ℝ → Set (EuclideanSpace ℝ (Fin n)) :=
    fun r => {z | ∀ j : Fin n, |z.ofLp j| ≤ r}
  have hbox_closed : ∀ r : ℝ, IsClosed (box r) := by
    intro r
    have heq : box r = ⋂ j : Fin n, {z : EuclideanSpace ℝ (Fin n) | |z.ofLp j| ≤ r} := by
      ext z
      simp [box]
    rw [heq]
    refine isClosed_iInter fun j => ?_
    have hcoord_cont : Continuous (fun z : EuclideanSpace ℝ (Fin n) => z.ofLp j) := by
      fun_prop
    exact isClosed_le (continuous_abs.comp hcoord_cont) continuous_const
  have hbox_meas : ∀ r : ℝ, MeasurableSet (box r) := fun r => (hbox_closed r).measurableSet
  have h_tail_tendsto : Tendsto (fun k : ℕ => γ (box (k : ℝ))ᶜ) atTop (𝓝 0) := by
    have h_inter : (⋂ k : ℕ, (box (k : ℝ))ᶜ) = ∅ := by
      ext z
      simp only [Set.mem_iInter, Set.mem_compl_iff, Set.mem_empty_iff_false, iff_false,
        not_forall, not_not]
      refine ⟨Nat.ceil ‖z‖, fun j => ?_⟩
      exact le_trans (PiLp.norm_apply_le z j) (Nat.le_ceil ‖z‖)
    have hlim := tendsto_measure_iInter_atTop
      (fun (k : ℕ) => (hbox_meas (k : ℝ)).compl.nullMeasurableSet)
      (fun k₁ k₂ hk => Set.compl_subset_compl.mpr (by
        intro z hz j
        exact le_trans (hz j) (by exact_mod_cast hk)))
      ⟨0, measure_ne_top γ _⟩
    simpa only [Function.comp_def, h_inter, measure_empty] using hlim
  have h_delta_pos : 0 < ε / (8 * M + 4 * ε + 4) := div_pos hε (by linarith)
  have h_ev := (tendsto_order.mp h_tail_tendsto).2
    (ENNReal.ofReal (ε / (8 * M + 4 * ε + 4))) (ENNReal.ofReal_pos.mpr h_delta_pos)
  obtain ⟨N₀, hN₀⟩ := eventually_atTop.mp h_ev
  obtain ⟨R₀, hR₀_pos, hR₀_supp⟩ : ∃ R₀ : ℝ, 0 < R₀ ∧ ∀ z, h z ≠ 0 → z ∈ box R₀ := by
    obtain ⟨R₁, hR₁⟩ := hh_supp.isBounded.subset_closedBall 0
    refine ⟨max R₁ 1, by positivity, fun z hz j => ?_⟩
    have hmem : z ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin n)) R₁ :=
      hR₁ (subset_tsupport h hz)
    rw [Metric.mem_closedBall, dist_zero_right] at hmem
    exact le_trans (PiLp.norm_apply_le z j) (le_trans hmem (le_max_left _ _))
  let R : ℝ := 2 * max R₀ (N₀ : ℝ) + 2
  have hR_pos : 0 < R := by positivity
  have hR₀_lt_half : R₀ < R / 2 := by
    have : R₀ ≤ max R₀ (N₀ : ℝ) := le_max_left _ _
    dsimp only [R]
    linarith
  have hR_half_ge_N₀ : (N₀ : ℝ) ≤ R / 2 := by
    have : (N₀ : ℝ) ≤ max R₀ (N₀ : ℝ) := le_max_right _ _
    dsimp only [R]
    linarith
  let K : Set (EuclideanSpace ℝ (Fin n)) := box (R / 2)
  let toBox : (Fin n → Circle) → EuclideanSpace ℝ (Fin n) := fun w =>
    WithLp.toLp 2 (fun j : Fin n => (R / (2 * Real.pi)) * Complex.arg (w j : ℂ))
  have hhS_cont : Continuous (fun w : Fin n → Circle => h (toBox w)) := by
    rw [continuous_iff_continuousAt]
    intro w
    by_cases hneg : ∃ j : Fin n, (w j : ℂ) = -1
    · obtain ⟨j, hj⟩ := hneg
      have hre_neg : ((w j : ℂ)).re = -1 := by rw [hj]; simp
      have hθ_lt : Real.cos (2 * Real.pi * R₀ / R) > -1 := by
        have hpos_angle : 0 < 2 * Real.pi * R₀ / R := by positivity
        have hlt_pi : 2 * Real.pi * R₀ / R < Real.pi := by
          rw [div_lt_iff₀ hR_pos]
          nlinarith [Real.pi_pos]
        have hlt_cos := Real.strictAntiOn_cos
          ⟨le_of_lt hpos_angle, le_of_lt hlt_pi⟩
          ⟨le_of_lt Real.pi_pos, le_rfl⟩ hlt_pi
        simpa [Real.cos_pi] using hlt_cos
      have hU_open : IsOpen
          {u : Fin n → Circle | ((u j : ℂ)).re < Real.cos (2 * Real.pi * R₀ / R)} :=
        isOpen_lt (Complex.continuous_re.comp (continuous_subtype_val.comp (continuous_apply j)))
          continuous_const
      have hw_mem : w ∈
          {u : Fin n → Circle | ((u j : ℂ)).re < Real.cos (2 * Real.pi * R₀ / R)} := by
        change ((w j : ℂ)).re < Real.cos (2 * Real.pi * R₀ / R)
        linarith
      have hzero_on : ∀ u ∈
          {u : Fin n → Circle | ((u j : ℂ)).re < Real.cos (2 * Real.pi * R₀ / R)},
          h (toBox u) = 0 := by
        intro u hu
        by_contra hne0
        have hbox_u := hR₀_supp (toBox u) hne0 j
        dsimp only [toBox, WithLp.ofLp_toLp] at hbox_u
        have harg_le : |Complex.arg (u j : ℂ)| ≤ 2 * Real.pi * R₀ / R := by
          have hpos_coef : 0 < R / (2 * Real.pi) := div_pos hR_pos (by positivity)
          rw [abs_mul, abs_of_pos hpos_coef] at hbox_u
          have hmul := (le_div_iff₀ hpos_coef).mpr (by
            simpa only [mul_comm] using hbox_u)
          calc
            |Complex.arg (u j : ℂ)| ≤ R₀ / (R / (2 * Real.pi)) := hmul
            _ = 2 * Real.pi * R₀ / R := by field_simp [ne_of_gt hR_pos, ne_of_gt Real.pi_pos]
        have hcos_ge : Real.cos (2 * Real.pi * R₀ / R) ≤ Real.cos (Complex.arg (u j : ℂ)) := by
          rw [← Real.cos_abs (Complex.arg (u j : ℂ))]
          have hlt_pi : 2 * Real.pi * R₀ / R ≤ Real.pi := by
            rw [div_le_iff₀ hR_pos]
            nlinarith [Real.pi_pos]
          exact Real.strictAntiOn_cos.antitoneOn
            ⟨abs_nonneg _, le_trans harg_le hlt_pi⟩
            ⟨by positivity, hlt_pi⟩ harg_le
        have hre_eq : ((u j : ℂ)).re = Real.cos (Complex.arg (u j : ℂ)) := by
          have h := Complex.cos_arg (Circle.coe_ne_zero (u j))
          have hnorm1 : ‖(u j : ℂ)‖ = 1 := Circle.norm_coe (u j)
          rw [hnorm1, div_one] at h
          exact h.symm
        have hu' : ((u j : ℂ)).re < Real.cos (2 * Real.pi * R₀ / R) := hu
        linarith
      have hev_zero : (fun u => h (toBox u)) =ᶠ[𝓝 w] fun _ => (0 : ℂ) :=
        Filter.eventually_of_mem (hU_open.mem_nhds hw_mem) hzero_on
      exact continuousAt_const.congr hev_zero.symm
    · push Not at hneg
      have htoBox_cont : ContinuousAt toBox w := by
        have hcoord : ∀ j : Fin n,
            ContinuousAt (fun u : Fin n → Circle =>
              (R / (2 * Real.pi)) * Complex.arg (u j : ℂ)) w := by
          intro j
          have hslit : (w j : ℂ) ∈ Complex.slitPlane := by
            rw [Complex.mem_slitPlane_iff]
            by_cases him : ((w j : ℂ)).im = 0
            · left
              have hnsq : ((w j : ℂ)).re ^ 2 + ((w j : ℂ)).im ^ 2 = 1 := by
                have := Circle.norm_coe (w j)
                have hsq := congrArg (fun t : ℝ => t ^ 2) this
                rw [Complex.sq_norm, Complex.normSq_apply] at hsq
                linarith
              rw [him] at hnsq
              have hre_eq : ((w j : ℂ)).re = 1 ∨ ((w j : ℂ)).re = -1 :=
                sq_eq_one_iff.mp (by linarith)
              rcases hre_eq with h1 | hm1
              · linarith
              · exfalso
                apply hneg j
                apply Complex.ext
                · simp [hm1]
                · simp [him]
            · right; exact him
          have harg_cont : ContinuousAt (fun u : Fin n → Circle => Complex.arg (u j : ℂ)) w :=
            ContinuousAt.comp (f := fun u : Fin n → Circle => (u j : ℂ))
              (Complex.continuousAt_arg hslit)
              (Continuous.continuousAt (continuous_subtype_val.comp (continuous_apply j)))
          exact continuousAt_const.mul harg_cont
        exact (PiLp.continuous_toLp 2 (fun _ : Fin n => ℝ)).continuousAt.comp
          (continuousAt_pi.mpr hcoord)
      exact hh_cont.continuousAt.comp htoBox_cont
  let hS : C(Fin n → Circle, ℂ) := ⟨fun w => h (toBox w), hhS_cont⟩
  have hSW := ContinuousMap.starSubalgebra_topologicalClosure_eq_top_of_separatesPoints
    (torusTrigSubalgebra n) (torusTrigSubalgebra_separatesPoints n)
  have hmem_clos : hS ∈ closure (torusTrigSubalgebra n : Set C(Fin n → Circle, ℂ)) := by
    change hS ∈ (torusTrigSubalgebra n).topologicalClosure
    rw [hSW]
    trivial
  rw [Metric.mem_closure_iff] at hmem_clos
  obtain ⟨T_S, hT_mem, hT_dist⟩ := hmem_clos (ε / 4) (by linarith)
  rcases hT_mem with ⟨s, c, hT_eq⟩
  let η_of : (Fin n → ℤ) → EuclideanSpace ℝ (Fin n) := fun k =>
    WithLp.toLp 2 (fun j : Fin n => (2 * Real.pi / R) * (k j : ℝ))
  let T : EuclideanSpace ℝ (Fin n) → ℂ := fun z =>
    ∑ k ∈ s, c k * Complex.exp (Complex.I * (inner ℝ (η_of k) z : ℂ))
  let toTorus : EuclideanSpace ℝ (Fin n) → (Fin n → Circle) := fun z j =>
    Circle.exp ((2 * Real.pi / R) * z.ofLp j)
  have hT_eq_TS : ∀ z : EuclideanSpace ℝ (Fin n), T z = T_S (toTorus z) := by
    intro z
    rw [hT_eq (toTorus z)]
    refine Finset.sum_congr rfl fun k _ => ?_
    congr 1
    rw [PiLp.inner_apply]
    simp only [RCLike.inner_apply, conj_trivial, η_of, Complex.ofReal_sum, Complex.ofReal_mul]
    rw [Finset.mul_sum, Complex.exp_sum]
    refine Finset.prod_congr rfl fun j _ => ?_
    dsimp only [toTorus]
    rw [Circle.coe_exp, ← Complex.exp_int_mul]
    congr 1
    push_cast
    ring
  have hT_on_K : ∀ z ∈ K, ‖h z - T z‖ ≤ ε / 4 := by
    intro z hz
    have htoBox_toTorus : h (toBox (toTorus z)) = h z := by
      by_cases hbd : ∃ j : Fin n, |z.ofLp j| = R / 2
      · obtain ⟨j, hj⟩ := hbd
        have hz0 : h z = 0 := by
          by_contra hne0
          have := hR₀_supp z hne0 j
          linarith
        have hbox0 : h (toBox (toTorus z)) = 0 := by
          by_contra hne0
          have h1 := hR₀_supp (toBox (toTorus z)) hne0 j
          dsimp only [toBox, toTorus, WithLp.ofLp_toLp] at h1
          have harg_pi : |Complex.arg ((Circle.exp ((2 * Real.pi / R) * z.ofLp j) : ℂ))| =
              Real.pi := by
            rw [Circle.coe_exp]
            rcases eq_or_eq_neg_of_abs_eq hj with hpos | hneg_j
            · have heq : ((2 * Real.pi / R) * z.ofLp j : ℝ) = Real.pi := by
                rw [hpos]; field_simp [ne_of_gt hR_pos]
              rw [heq, Complex.exp_pi_mul_I, Complex.arg_neg_one, abs_of_pos Real.pi_pos]
            · have heq : ((2 * Real.pi / R) * z.ofLp j : ℝ) = -Real.pi := by
                rw [hneg_j]; field_simp [ne_of_gt hR_pos]
              rw [heq]
              have hexp : Complex.exp ((-Real.pi : ℝ) * Complex.I) = -1 := by
                rw [Complex.ofReal_neg, neg_mul, Complex.exp_neg, Complex.exp_pi_mul_I,
                  inv_neg, inv_one]
              rw [hexp, Complex.arg_neg_one, abs_of_pos Real.pi_pos]
          rw [abs_mul, abs_of_pos (div_pos hR_pos (by positivity)), harg_pi] at h1
          have h2 : R / (2 * Real.pi) * Real.pi = R / 2 := by
            field_simp [ne_of_gt Real.pi_pos]
          linarith
        rw [hz0, hbox0]
      · push Not at hbd
        have heq_vec : toBox (toTorus z) = z := by
          ext j
          dsimp only [toBox, toTorus, WithLp.ofLp_toLp]
          rw [Circle.coe_exp]
          have hlt : |z.ofLp j| < R / 2 := lt_of_le_of_ne (hz j) (hbd j)
          have hangle_lt : |(2 * Real.pi / R) * z.ofLp j| < Real.pi := by
            rw [abs_mul, abs_of_pos (div_pos (by positivity) hR_pos)]
            calc
              (2 * Real.pi / R) * |z.ofLp j| < (2 * Real.pi / R) * (R / 2) :=
                mul_lt_mul_of_pos_left hlt (div_pos (by positivity) hR_pos)
              _ = Real.pi := by field_simp [ne_of_gt hR_pos]
          rw [Complex.exp_mul_I, Complex.arg_cos_add_sin_mul_I
            ⟨(abs_lt.mp hangle_lt).1, le_of_lt (abs_lt.mp hangle_lt).2⟩]
          field_simp [ne_of_gt hR_pos, ne_of_gt Real.pi_pos]
        rw [heq_vec]
    have hdiff_S : dist (hS (toTorus z)) (T_S (toTorus z)) ≤ dist hS T_S :=
      ContinuousMap.dist_apply_le_dist _
    rw [dist_eq_norm] at hdiff_S
    dsimp only [hS, ContinuousMap.coe_mk] at hdiff_S
    rw [htoBox_toTorus, ← hT_eq_TS z] at hdiff_S
    exact le_of_lt (lt_of_le_of_lt hdiff_S hT_dist)
  have hT_global_bound : ∀ z : EuclideanSpace ℝ (Fin n), ‖T z‖ ≤ M + ε / 4 := by
    intro z
    rw [hT_eq_TS z]
    have hdiff_S : dist (hS (toTorus z)) (T_S (toTorus z)) ≤ dist hS T_S :=
      ContinuousMap.dist_apply_le_dist _
    rw [dist_eq_norm] at hdiff_S
    have h1 : ‖h (toBox (toTorus z)) - T_S (toTorus z)‖ < ε / 4 :=
      lt_of_le_of_lt hdiff_S hT_dist
    have h2 : ‖T_S (toTorus z)‖ ≤ ‖h (toBox (toTorus z))‖ +
        ‖h (toBox (toTorus z)) - T_S (toTorus z)‖ := by
      calc
        ‖T_S (toTorus z)‖ = ‖h (toBox (toTorus z)) -
            (h (toBox (toTorus z)) - T_S (toTorus z))‖ := by congr 1; ring
        _ ≤ ‖h (toBox (toTorus z))‖ + ‖h (toBox (toTorus z)) - T_S (toTorus z)‖ :=
            norm_sub_le _ _
    linarith [hM_bound (toBox (toTorus z))]
  have hT_int : Integrable T γ := by
    refine integrable_finset_sum_aux s
      (fun k z => c k * Complex.exp (Complex.I * (inner ℝ (η_of k) z : ℂ))) fun k _ => ?_
    refine Integrable.const_mul ?_ (c k)
    refine Integrable.of_bound (Measurable.aestronglyMeasurable (by fun_prop)) 1
      (ae_of_all _ fun z => ?_)
    rw [Complex.norm_exp]
    have hre : (Complex.I * (inner ℝ (η_of k) z : ℂ)).re = 0 := by
      simp [mul_re, I_re, I_im, ofReal_re, ofReal_im]
    rw [hre, Real.exp_zero]
  have h_tail_N₀ : γ Kᶜ ≤ ENNReal.ofReal (ε / (8 * M + 4 * ε + 4)) := by
    have hsub : Kᶜ ⊆ (box (N₀ : ℝ))ᶜ :=
      Set.compl_subset_compl.mpr fun z hz => fun j => le_trans (hz j) hR_half_ge_N₀
    exact le_trans (measure_mono hsub) (hN₀ N₀ le_rfl).le
  have hhT_int : Integrable (fun z => ‖h z - T z‖) γ :=
    (hh_int.sub hT_int).norm
  have h_hT_dist : ∫ z, ‖h z - T z‖ ∂γ ≤ ε / 2 := by
    rw [← integral_add_compl (hbox_meas (R / 2)) hhT_int]
    have h_on_K : ∫ z in K, ‖h z - T z‖ ∂γ ≤ ε / 4 := by
      calc
        ∫ z in K, ‖h z - T z‖ ∂γ ≤ ∫ _z in K, (ε / 4 : ℝ) ∂γ :=
          setIntegral_mono_on hhT_int.integrableOn (integrableOn_const (hs := measure_ne_top γ K))
            (hbox_meas (R / 2)) hT_on_K
        _ = (ε / 4) * γ.real K := by simp [Measure.real, mul_comm]
        _ ≤ (ε / 4) * 1 := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          have : γ K ≤ 1 := by
            calc
              γ K ≤ γ Set.univ := measure_mono (Set.subset_univ K)
              _ = 1 := measure_univ
          exact ENNReal.toReal_le_of_le_ofReal zero_le_one (by simpa using this)
        _ = ε / 4 := mul_one _
    have h_off_K : ∫ z in Kᶜ, ‖h z - T z‖ ∂γ ≤ ε / 4 := by
      have hle_tail : ∀ z ∈ Kᶜ, ‖h z - T z‖ ≤ 2 * M + ε + 1 := by
        intro z _
        calc
          ‖h z - T z‖ ≤ ‖h z‖ + ‖T z‖ := norm_sub_le _ _
          _ ≤ M + (M + ε / 4) := add_le_add (hM_bound z) (hT_global_bound z)
          _ ≤ 2 * M + ε + 1 := by linarith
      calc
        ∫ z in Kᶜ, ‖h z - T z‖ ∂γ ≤ ∫ _z in Kᶜ, (2 * M + ε + 1 : ℝ) ∂γ :=
          setIntegral_mono_on hhT_int.integrableOn
            (integrableOn_const (hs := measure_ne_top γ Kᶜ))
            (hbox_meas (R / 2)).compl hle_tail
        _ = (2 * M + ε + 1) * γ.real Kᶜ := by simp [Measure.real, mul_comm]
        _ ≤ (2 * M + ε + 1) * (ε / (8 * M + 4 * ε + 4)) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          exact ENNReal.toReal_le_of_le_ofReal (by positivity) h_tail_N₀
        _ = ε / 4 := by
          have hne_den : 8 * M + 4 * ε + 4 ≠ 0 := by linarith
          field_simp [hne_den]
          ring
    linarith
  refine ⟨T, hT_int, ?_, ?_⟩
  · calc
      ∫ z, ‖g z - T z‖ ∂γ
          ≤ ∫ z, (‖g z - h z‖ + ‖h z - T z‖) ∂γ := by
            refine integral_mono_of_nonneg (ae_of_all _ fun _ => norm_nonneg _)
              ((hg.sub hh_int).norm.add hhT_int)
              (ae_of_all _ fun z => ?_)
            calc
              ‖g z - T z‖ = ‖(g z - h z) + (h z - T z)‖ := by congr 1; ring
              _ ≤ ‖g z - h z‖ + ‖h z - T z‖ := norm_add_le _ _
      _ = (∫ z, ‖g z - h z‖ ∂γ) + (∫ z, ‖h z - T z‖ ∂γ) :=
          integral_add (hg.sub hh_int).norm hhT_int
      _ ≤ ε / 2 + ε / 2 := add_le_add hh_dist h_hT_dist
      _ = ε := add_halves ε
  · have hT_eq_int : ∀ m,
        (∫ z, T z * φ m z ∂γ) =
          ∑ k ∈ s, c k * ∫ z, Complex.exp (Complex.I * (inner ℝ (η_of k) z : ℂ)) * φ m z ∂γ := by
      intro m
      have h_integrand :
          (fun z => T z * φ m z) =
            fun z => ∑ k ∈ s,
              c k * (Complex.exp (Complex.I * (inner ℝ (η_of k) z : ℂ)) * φ m z) := by
        funext z
        dsimp only [T]
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun k _ => by ring
      rw [h_integrand, integral_finset_sum_aux]
      · refine Finset.sum_congr rfl fun k _ => integral_const_mul _ _
      · intro k _
        refine Integrable.const_mul ?_ (c k)
        refine Integrable.of_bound (Measurable.aestronglyMeasurable (by fun_prop)) 1
          (ae_of_all _ fun z => ?_)
        rw [norm_mul, Complex.norm_exp]
        have hre : (Complex.I * (inner ℝ (η_of k) z : ℂ)).re = 0 := by
          simp [mul_re, I_re, I_im, ofReal_re, ofReal_im]
        rw [hre, Real.exp_zero, one_mul]
        exact hφ_bound m z
    simp_rw [hT_eq_int]
    refine tendsto_finset_sum_zero_aux s
      (fun k m => c k * ∫ z, Complex.exp (Complex.I * (inner ℝ (η_of k) z : ℂ)) * φ m z ∂γ)
      fun k _ => ?_
    simpa only [mul_zero] using
      (oscillatory_character_tendsto_zero hmap hA hdiag ξ hne hβ (η_of k)
        W hW v lam_min _hlam_nonneg hlam_top hW_zero hcomp hv_norm).const_mul (c k)

end IQPScaleExpansion
