/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.Moments
import Mathlib.Tactic

/-!
# Asymptotic & Finite-Scale Predictor Energy (Theorem 3 & Proposition 3)

Formalizes `thm:energy` and `prop:finite`:
1. `ginfEntry`, `ginfQuadForm`: Exact definition of `G_∞(x_i, x_j)` from `(eq:Ginf)`.
2. `ginfEntry_diag`: Diagonal entries of `G_∞` equal `(∑ p, m p) / 16^n`.
3. `ginfQuadForm_nonneg`: Positive semidefiniteness `aᵀ G_∞ a ≥ 0`.
4. `ginfQuadForm_le_trace_bound`: Trace bound `aᵀ G_∞ a ≤ N * ‖a‖_2^2 * (|Q(β)| / 16^n)`.
5. `quadForm_sub_le_entry_sup_mul_l1_sq`: Entrywise error transfer
   `|aᵀ G a - aᵀ G_∞ a| ≤ ε * (∑ i, |a i|)^2` (`prop:finite`).
6. `energy_tendsto_ginf`: Limit `aᵀ G_m a → aᵀ G_∞ a` as `ε_m → 0` (`thm:energy`).
-/

public section

namespace IQPScaleExpansion

open Complex Filter Topology

/-- Complex entry `(G_∞)_{i,j}` in `(eq:Ginf)`:
`16^{-n} ∑_{p} m(p) exp(i Δ_p(x_i)) conj(exp(i Δ_p(x_j)))`. -/
noncomputable def ginfEntry {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) (m : ι → ℝ) (Δ : ι → Fin N → ℝ) (i j : Fin N) : ℂ :=
  ((16 : ℂ) ^ n)⁻¹ *
    ∑ p : ι, (m p : ℂ) *
      Complex.exp (Complex.I * (Δ p i : ℂ)) *
      starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ)))

/-- Quadratic form `aᵀ G_∞ a` for real weights `a : Fin N → ℝ`. -/
noncomputable def ginfQuadForm {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) (m : ι → ℝ) (Δ : ι → Fin N → ℝ) (a : Fin N → ℝ) : ℝ :=
  (∑ i : Fin N, ∑ j : Fin N, (a i : ℂ) * ginfEntry n m Δ i j * (a j : ℂ)).re

/-- `thm:energy` diagonal identity: `(G_∞)_{i,i} = (∑ p, m p) / 16^n`. -/
theorem ginfEntry_diag {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) (m : ι → ℝ) (Δ : ι → Fin N → ℝ) (i : Fin N) :
    ginfEntry n m Δ i i = ((∑ p : ι, m p : ℝ) : ℂ) / (16 : ℂ) ^ n := by
  unfold ginfEntry
  have hunit : ∀ p : ι,
      Complex.exp (Complex.I * (Δ p i : ℂ)) *
        starRingEnd ℂ (Complex.exp (Complex.I * (Δ p i : ℂ))) = 1 := by
    intro p
    rw [← Complex.exp_conj, ← Complex.exp_add]
    have hzero :
        Complex.I * (Δ p i : ℂ) + starRingEnd ℂ (Complex.I * (Δ p i : ℂ)) = 0 := by
      simp [map_mul, Complex.conj_I, Complex.conj_ofReal]
    rw [hzero, Complex.exp_zero]
  have hsum :
      ∑ p : ι, (m p : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ)) *
        starRingEnd ℂ (Complex.exp (Complex.I * (Δ p i : ℂ))) =
      ((∑ p : ι, m p : ℝ) : ℂ) := by
    rw [Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [mul_assoc, hunit p, mul_one]
  rw [hsum, div_eq_inv_mul]

/-- Exact sum-of-squares representation of `aᵀ G_∞ a`. -/
theorem ginfQuadForm_eq_sum_norm_sq {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) (m : ι → ℝ) (Δ : ι → Fin N → ℝ) (a : Fin N → ℝ) :
    ginfQuadForm n m Δ a =
      ((16 : ℝ) ^ n)⁻¹ *
        ∑ p : ι, m p * ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 := by
  unfold ginfQuadForm ginfEntry
  have hre_eq :
      ∑ i : Fin N, ∑ j : Fin N,
        (a i : ℂ) * (((16 : ℂ) ^ n)⁻¹ *
          ∑ p : ι, (m p : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ)) *
            starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ)))) * (a j : ℂ) =
      (((16 : ℝ) ^ n)⁻¹ *
        ∑ p : ι, m p *
          ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 : ℝ) := by
    have hfactor :
        ∀ p : ι,
          (m p : ℂ) *
            ((∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
              starRingEnd ℂ (∑ j : Fin N, (a j : ℂ) * Complex.exp (Complex.I * (Δ p j : ℂ)))) =
          ((m p * ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 : ℝ) :
            ℂ) := by
      intro p
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
      push_cast
      ring
    have hswap :
        ∑ i : Fin N, ∑ j : Fin N,
          (a i : ℂ) * (((16 : ℂ) ^ n)⁻¹ *
            ∑ p : ι, (m p : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ)) *
              starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ)))) * (a j : ℂ) =
        ((16 : ℂ) ^ n)⁻¹ * ∑ p : ι, (m p : ℂ) *
          ((∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
                starRingEnd ℂ (∑ j : Fin N, (a j : ℂ) *
                  Complex.exp (Complex.I * (Δ p j : ℂ)))) := by
      calc
        ∑ i : Fin N, ∑ j : Fin N,
            (a i : ℂ) * (((16 : ℂ) ^ n)⁻¹ *
              ∑ p : ι, (m p : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ)) *
                starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ)))) * (a j : ℂ)
          = ∑ i : Fin N, ∑ j : Fin N, ∑ p : ι,
              ((16 : ℂ) ^ n)⁻¹ * ((m p : ℂ) *
                ((a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
                ((a j : ℂ) * starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ))))) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
            refine Finset.sum_congr rfl fun p _ => by ring
        _ = ∑ i : Fin N, ∑ p : ι, ∑ j : Fin N,
              ((16 : ℂ) ^ n)⁻¹ * ((m p : ℂ) *
                ((a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
                ((a j : ℂ) * starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ))))) := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ p : ι, ∑ i : Fin N, ∑ j : Fin N,
              ((16 : ℂ) ^ n)⁻¹ * ((m p : ℂ) *
                ((a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
                ((a j : ℂ) * starRingEnd ℂ (Complex.exp (Complex.I * (Δ p j : ℂ))))) := by
            rw [Finset.sum_comm]
        _ = ((16 : ℂ) ^ n)⁻¹ * ∑ p : ι, (m p : ℂ) *
              ((∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))) *
                starRingEnd ℂ
                  (∑ j : Fin N, (a j : ℂ) * Complex.exp (Complex.I * (Δ p j : ℂ)))) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun p _ => ?_
            simp_rw [map_sum, Finset.sum_mul, Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [map_mul, Complex.conj_ofReal]
            ring
    rw [hswap]
    simp_rw [hfactor]
    push_cast
    rfl
  rw [hre_eq, Complex.ofReal_re]

/-- `thm:energy` positive semidefiniteness: `aᵀ G_∞ a ≥ 0` whenever `m p ≥ 0`. -/
theorem ginfQuadForm_nonneg {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) {m : ι → ℝ} (hm : ∀ p, 0 ≤ m p) (Δ : ι → Fin N → ℝ) (a : Fin N → ℝ) :
    0 ≤ ginfQuadForm n m Δ a := by
  rw [ginfQuadForm_eq_sum_norm_sq]
  refine mul_nonneg (by positivity) ?_
  exact Finset.sum_nonneg fun p _ => mul_nonneg (hm p) (sq_nonneg _)

/-- `thm:energy` trace bound: `aᵀ G_∞ a ≤ N * (∑ i, a_i^2) * ((∑ p, m p) / 16^n)`. -/
theorem ginfQuadForm_le_trace_bound {ι : Type*} [Fintype ι] {N : ℕ}
    (n : ℕ) {m : ι → ℝ} (hm : ∀ p, 0 ≤ m p) (Δ : ι → Fin N → ℝ) (a : Fin N → ℝ) :
    ginfQuadForm n m Δ a ≤
      (N : ℝ) * (∑ i : Fin N, (a i) ^ 2) * ((∑ p : ι, m p) / (16 : ℝ) ^ n) := by
  rw [ginfQuadForm_eq_sum_norm_sq]
  have hcs : (∑ i : Fin N, |a i|) ^ 2 ≤ (N : ℝ) * ∑ i : Fin N, (a i) ^ 2 := by
    have hnonneg : 0 ≤ ∑ i : Fin N, ∑ j : Fin N, (|a i| - |a j|) ^ 2 :=
      Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hexp :
        ∑ i : Fin N, ∑ j : Fin N, (|a i| - |a j|) ^ 2 =
          2 * (N : ℝ) * (∑ i : Fin N, (a i) ^ 2) - 2 * (∑ i : Fin N, |a i|) ^ 2 := by
      have hterm : ∀ i j : Fin N,
          (|a i| - |a j|) ^ 2 = (a i) ^ 2 + (a j) ^ 2 - 2 * (|a i| * |a j|) := by
        intro i j
        have hi : |a i| ^ 2 = (a i) ^ 2 := sq_abs (a i)
        have hj : |a j| ^ 2 = (a j) ^ 2 := sq_abs (a j)
        linarith [show (|a i| - |a j|) ^ 2 = |a i| ^ 2 + |a j| ^ 2 - 2 * (|a i| * |a j|) by ring]
      simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.mul_sum, ← Finset.sum_mul]
      ring
    linarith
  have hterm_le : ∀ p : ι,
      ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 ≤
        (N : ℝ) * ∑ i : Fin N, (a i) ^ 2 := by
    intro p
    have hnorm :
        ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ≤
          ∑ i : Fin N, |a i| := by
      calc
        ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖
            ≤ ∑ i : Fin N, ‖(a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ :=
              norm_sum_le _ _
        _ = ∑ i : Fin N, |a i| := by
              refine Finset.sum_congr rfl fun i _ => ?_
              rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, Complex.norm_exp]
              have hre : (Complex.I * (Δ p i : ℂ)).re = 0 := by
                simp [mul_re, I_re, I_im, ofReal_re, ofReal_im]
              rw [hre, Real.exp_zero, mul_one]
    have hsq :
        ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 ≤
          (∑ i : Fin N, |a i|) ^ 2 := by
      nlinarith [norm_nonneg (∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))),
        Finset.sum_nonneg (s := Finset.univ) (f := fun i : Fin N => |a i|) fun _ _ => abs_nonneg _]
    exact le_trans hsq hcs
  have hsum_le :
      ∑ p : ι, m p * ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2 ≤
        (∑ p : ι, m p) * ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun p _ => mul_le_mul_of_nonneg_left (hterm_le p) (hm p)
  have hmul := mul_le_mul_of_nonneg_left hsum_le (by positivity : (0 : ℝ) ≤ ((16 : ℝ) ^ n)⁻¹)
  calc
    ((16 : ℝ) ^ n)⁻¹ *
        ∑ p : ι, m p * ‖∑ i : Fin N, (a i : ℂ) * Complex.exp (Complex.I * (Δ p i : ℂ))‖ ^ 2
        ≤ ((16 : ℝ) ^ n)⁻¹ * ((∑ p : ι, m p) * ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2)) := hmul
    _ = (N : ℝ) * (∑ i : Fin N, (a i) ^ 2) * ((∑ p : ι, m p) / (16 : ℝ) ^ n) := by ring

/-- `prop:finite` quadratic-form perturbation bound:
if `|G i j - G_inf i j| ≤ ε` for all `i, j`, then
`|aᵀ G a - aᵀ G_inf a| ≤ ε * (∑ i, |a i|)^2`. -/
theorem quadForm_sub_le_entry_sup_mul_l1_sq {N : ℕ}
    (G G_inf : Fin N → Fin N → ℝ) (a : Fin N → ℝ) {ε : ℝ}
    (hdiff : ∀ i j : Fin N, |G i j - G_inf i j| ≤ ε) :
    |(∑ i : Fin N, ∑ j : Fin N, a i * G i j * a j) -
      (∑ i : Fin N, ∑ j : Fin N, a i * G_inf i j * a j)| ≤
      ε * (∑ i : Fin N, |a i|) ^ 2 := by
  have hsub :
      (∑ i : Fin N, ∑ j : Fin N, a i * G i j * a j) -
        (∑ i : Fin N, ∑ j : Fin N, a i * G_inf i j * a j) =
      ∑ i : Fin N, ∑ j : Fin N, a i * (G i j - G_inf i j) * a j := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hsub]
  calc
    |∑ i : Fin N, ∑ j : Fin N, a i * (G i j - G_inf i j) * a j|
        ≤ ∑ i : Fin N, |∑ j : Fin N, a i * (G i j - G_inf i j) * a j| :=
          Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin N, ∑ j : Fin N, |a i * (G i j - G_inf i j) * a j| :=
          Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i : Fin N, ∑ j : Fin N, ε * (|a i| * |a j|) := by
          refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
          rw [abs_mul, abs_mul]
          have h := mul_le_mul_of_nonneg_right (hdiff i j)
            (mul_nonneg (abs_nonneg (a i)) (abs_nonneg (a j)))
          linarith
    _ = ε * (∑ i : Fin N, |a i|) ^ 2 := by
          simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
          ring

/-- `thm:energy` convergence: if `|G_m i j - G_inf i j| ≤ ε_m` and `ε_m → 0`, then
`aᵀ G_m a → aᵀ G_inf a`. -/
theorem energy_tendsto_ginf {N : ℕ} {κ : Type*} {l : Filter κ}
    (G : κ → Fin N → Fin N → ℝ) (G_inf : Fin N → Fin N → ℝ)
    (a : Fin N → ℝ) (ε : κ → ℝ)
    (hdiff : ∀ k i j, |G k i j - G_inf i j| ≤ ε k)
    (hε : Tendsto ε l (𝓝 0)) :
    Tendsto (fun k => ∑ i : Fin N, ∑ j : Fin N, a i * G k i j * a j) l
      (𝓝 (∑ i : Fin N, ∑ j : Fin N, a i * G_inf i j * a j)) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  have hnonneg : ∀ k, 0 ≤
      ‖(∑ i : Fin N, ∑ j : Fin N, a i * G k i j * a j) -
        (∑ i : Fin N, ∑ j : Fin N, a i * G_inf i j * a j)‖ := fun _ => norm_nonneg _
  have hle : ∀ k,
      ‖(∑ i : Fin N, ∑ j : Fin N, a i * G k i j * a j) -
        (∑ i : Fin N, ∑ j : Fin N, a i * G_inf i j * a j)‖ ≤
      ε k * (∑ i : Fin N, |a i|) ^ 2 := fun k => by
    rw [Real.norm_eq_abs]
    exact quadForm_sub_le_entry_sup_mul_l1_sq (G k) G_inf a (hdiff k)
  have hrhs : Tendsto (fun k => ε k * (∑ i : Fin N, |a i|) ^ 2) l (𝓝 0) := by
    simpa using hε.mul_const ((∑ i : Fin N, |a i|) ^ 2)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hrhs hnonneg hle

end IQPScaleExpansion
