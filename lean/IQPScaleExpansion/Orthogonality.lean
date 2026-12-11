/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.Filters
public import IQPScaleExpansion.Loewner
import Mathlib.Tactic

/-!
# Asymptotic Risk, Bias-Variance Orthogonality, and Filter Corollaries (Theorem 4.5 & Corollary 4.6)

Formalizes `thm:orth` and `cor:filters`:
1. Exact orthogonal decomposition of the asymptotic MSE into irreducible target variance
   `Var(g_0)`, squared mean-shrinkage bias `(𝔼[g_0] - b̂ - c_a)^2`, and random-phase variance
   `aᵀ G_⊥ a`.
2. Optimal constant lower bound `Var(g_0)` for any post-hoc filter.
3. Dual energy bounds for contractive (`𝒢_λ`) and bounded-gain filters, and `n → ∞` decay rates.
-/

public section

namespace IQPScaleExpansion

/-- Asymptotic MSE functional `Var(g_0) + (μ_0 - b̂ - c_a)^2 + aᵀ G_⊥ a`. -/
@[expose] noncomputable def asympRisk {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (mu0 m2 bhat : ℝ) (a : Fin N → ℝ) : ℝ :=
  let ca := (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i
  (m2 - mu0 ^ 2) + (mu0 - bhat - ca) ^ 2 + quadForm (Gperp Δ) a

/-- Theorem 4.5(a): Expansion of `𝔼[(b̂ + f_a(X) - g_0(Z))^2]` in the `λ_min → ∞` limit yields
`Var(g_0) + (𝔼[g_0] - b̂ - c_a)^2 + aᵀ G_⊥ a`. -/
theorem asympRisk_expansion {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (mu0 m2 bhat : ℝ) (a : Fin N → ℝ) :
    let ca := (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i
    bhat ^ 2 + 2 * bhat * ca - 2 * bhat * mu0 + quadForm (Ginf Δ) a - 2 * ca * mu0 + m2 =
      asympRisk Δ mu0 m2 bhat a := by
  intro ca
  have hG : Ginf Δ = fun i j => 1 / (4 : ℝ) ^ n + Gperp Δ i j := by
    funext i j; exact Ginf_eq_rankOne_add_Gperp Δ hdiag i j
  have hdecomp : quadForm (Ginf Δ) a = ca ^ 2 + quadForm (Gperp Δ) a := by
    rw [hG, quadForm_add, quadForm_const]
    congr 1
    have h4 : (4 : ℝ) ^ n = ((2 : ℝ) ^ n) ^ 2 := by
      rw [← pow_mul, mul_comm, pow_mul]; norm_num
    dsimp only [ca]
    rw [h4]
    ring
  unfold asympRisk
  dsimp only
  rw [hdecomp]
  ring

/-- Theorem 4.5(b): For centered weights `1ᵀ a = 0`, `c_a = 0` and the asymptotic risk reduces to
`Var(g_0) + (𝔼[g_0] - b̂)^2 + aᵀ G_⊥ a`. -/
theorem asympRisk_centered {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (mu0 m2 bhat : ℝ) (a : Fin N → ℝ) (hsum : ∑ i : Fin N, a i = 0) :
    asympRisk Δ mu0 m2 bhat a = (m2 - mu0 ^ 2) + (mu0 - bhat) ^ 2 + quadForm (Gperp Δ) a := by
  unfold asympRisk
  dsimp only
  rw [hsum, mul_zero, sub_zero]

/-- Corollary 4.6(a): No post-hoc filter or weight choice beats `Var(g_0)`, with equality iff
`b̂ + c_a = 𝔼[g_0]` and `aᵀ G_⊥ a = 0`. -/
theorem asympRisk_ge_var {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (mu0 m2 bhat : ℝ) (a : Fin N → ℝ) :
    m2 - mu0 ^ 2 ≤ asympRisk Δ mu0 m2 bhat a ∧
      (asympRisk Δ mu0 m2 bhat a = m2 - mu0 ^ 2 ↔
        bhat + (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i = mu0 ∧ quadForm (Gperp Δ) a = 0) := by
  have hperp : 0 ≤ quadForm (Gperp Δ) a := (Gperp_loewner_bounds hn Δ hdiag a).1
  unfold asympRisk
  dsimp only
  set ca := (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i
  have hsq : 0 ≤ (mu0 - bhat - ca) ^ 2 := sq_nonneg _
  refine ⟨by linarith, ?_⟩
  constructor
  · intro heq
    have hsq0 : (mu0 - bhat - ca) ^ 2 = 0 := by linarith
    have hp0 : quadForm (Gperp Δ) a = 0 := by linarith
    have hlin : mu0 - bhat - ca = 0 := sq_eq_zero_iff.mp hsq0
    exact ⟨by linarith, hp0⟩
  · rintro ⟨hb, hp0⟩
    have hlin : mu0 - bhat - ca = 0 := by linarith
    rw [hlin, hp0]
    ring

/-- Corollary 4.6(b1): Dual asymptotic energy bound for contractive filters `φ̃ ∈ 𝒢_λ`. -/
theorem contractive_asymp_energy_bound {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0)
    {lam : ℝ} {mu phi c a : Fin N → ℝ}
    (hlam : 0 < lam) (hmu : ∀ m, 0 ≤ mu m) (hphi : IsContractive lam mu phi)
    (hweight : (N : ℝ) * ∑ i : Fin N, (a i) ^ 2 = scaledWeightNormSq N phi c)
    (hrkhs : quadForm (Kmat Δ) a = rkhsNormSqFilter N mu phi c)
    (hG_trace : quadForm (Ginf Δ) a ≤
      ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) :
    quadForm (Ginf Δ) a ≤
      min ((empNormSq N c / lam ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n)
        (empNormSq N c / (4 * lam * (2 : ℝ) ^ n)) := by
  refine le_min ?_ ?_
  · have hw := (contractive_weight_norm_sq_le (c := c) hlam hmu hphi).1.trans
      (contractive_weight_norm_sq_le (c := c) hlam hmu hphi).2
    rw [← hweight] at hw
    have hq : 0 ≤ (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n := by positivity
    calc
      quadForm (Ginf Δ) a ≤
          ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n :=
        hG_trace
      _ = ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) *
          ((Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) := by ring
      _ ≤ (empNormSq N c / lam ^ 2) *
          ((Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) :=
        mul_le_mul_of_nonneg_right hw hq
      _ = (empNormSq N c / lam ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n := by ring
  · have hr := (contractive_rkhs_norm_sq_le (c := c) hlam hmu hphi).1.trans
      (contractive_rkhs_norm_sq_le (c := c) hlam hmu hphi).2
    rw [← hrkhs] at hr
    have hG := (Ginf_rkhs_bound hn Δ hdiag a).2.1
    calc
      quadForm (Ginf Δ) a ≤ (1 / (2 : ℝ) ^ n) * quadForm (Kmat Δ) a := hG
      _ ≤ (1 / (2 : ℝ) ^ n) * (empNormSq N c / (4 * lam)) :=
        mul_le_mul_of_nonneg_left hr (by positivity)
      _ = empNormSq N c / (4 * lam * (2 : ℝ) ^ n) := by ring

/-- Corollary 4.6(b2): Dual asymptotic energy bound for bounded-gain filters. -/
theorem bounded_gain_asymp_energy_bound {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0)
    {C : ℝ} {mu phi c a : Fin N → ℝ}
    (hphi : ∀ m, 0 ≤ phi m ∧ phi m ≤ C) (hprod : ∀ m, phi m * mu m ≤ 1)
    (hweight : (N : ℝ) * ∑ i : Fin N, (a i) ^ 2 = scaledWeightNormSq N phi c)
    (hrkhs : quadForm (Kmat Δ) a = rkhsNormSqFilter N mu phi c)
    (hG_trace : quadForm (Ginf Δ) a ≤
      ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) :
    quadForm (Ginf Δ) a ≤
      min ((C ^ 2 * empNormSq N c) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n)
        (C * empNormSq N c / (2 : ℝ) ^ n) := by
  refine le_min ?_ ?_
  · have hw := bounded_gain_weight_norm_sq (c := c) hphi
    rw [← hweight] at hw
    have hq : 0 ≤ (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n := by positivity
    calc
      quadForm (Ginf Δ) a ≤
          ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n :=
        hG_trace
      _ = ((N : ℝ) * ∑ i : Fin N, (a i) ^ 2) *
          ((Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) := by ring
      _ ≤ (C ^ 2 * empNormSq N c) *
          ((Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n) :=
        mul_le_mul_of_nonneg_right hw hq
      _ = (C ^ 2 * empNormSq N c) * (Nat.card (Q0 (pathGraph n)) : ℝ) / (16 : ℝ) ^ n := by ring
  · have hr := bounded_gain_rkhs_norm_sq (c := c) hphi hprod
    rw [← hrkhs] at hr
    have hG := (Ginf_rkhs_bound hn Δ hdiag a).2.1
    calc
      quadForm (Ginf Δ) a ≤ (1 / (2 : ℝ) ^ n) * quadForm (Kmat Δ) a := hG
      _ ≤ (1 / (2 : ℝ) ^ n) * (C * empNormSq N c) :=
        mul_le_mul_of_nonneg_left hr (by positivity)
      _ = C * empNormSq N c / (2 : ℝ) ^ n := by ring

/-- Corollary 4.6(c1): Deviation of uncentered asymptotic risk from `𝔼[g_0^2]` is bounded by
`E_n + 2 √E_n |𝔼[g_0]|` where `E_n = aᵀ G_∞ a`. -/
theorem uncentered_risk_to_second_moment {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (mu0 m2 : ℝ) (a : Fin N → ℝ) :
    |asympRisk Δ mu0 m2 0 a - m2| ≤
      quadForm (Ginf Δ) a + 2 * Real.sqrt (quadForm (Ginf Δ) a) * |mu0| := by
  have hdecomp := (Ginf_rkhs_bound hn Δ hdiag a).1
  have hperp := (Gperp_loewner_bounds hn Δ hdiag a).1
  set ca := (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i
  set En := quadForm (Ginf Δ) a
  have hca_sq_le : ca ^ 2 ≤ En := by linarith
  have hEn_nonneg : 0 ≤ En := le_trans (sq_nonneg ca) hca_sq_le
  have hca_abs : |ca| ≤ Real.sqrt En := by
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt hca_sq_le
  have hdiff : asympRisk Δ mu0 m2 0 a - m2 = En - 2 * ca * mu0 := by
    unfold asympRisk
    dsimp only
    rw [hdecomp]
    ring
  rw [hdiff]
  calc
    |En - 2 * ca * mu0| ≤ |En| + |2 * ca * mu0| := abs_sub _ _
    _ = En + 2 * |ca| * |mu0| := by
      rw [abs_of_nonneg hEn_nonneg, abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    _ ≤ En + 2 * Real.sqrt En * |mu0| := by
      have hmul : 2 * |ca| * |mu0| ≤ 2 * Real.sqrt En * |mu0| :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hca_abs (by norm_num : (0 : ℝ) ≤ 2)) (abs_nonneg mu0)
      linarith

/-- Corollary 4.6(c2): For intercepted QKRR (`1ᵀ a = 0`, `λ ‖f_a‖_{ℋ_K}^2 ≤ Y`), the excess risk
`aᵀ G_⊥ a` decays exponentially as `≤ Y / (2^{n+2} λ)`. -/
theorem intercepted_excess_risk_bound {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0)
    {lam Y : ℝ} (hlam : 0 < lam) (a : Fin N → ℝ)
    (hsum : ∑ i : Fin N, a i = 0)
    (hrkhs : lam * quadForm (Kmat Δ) a ≤ Y) :
    quadForm (Gperp Δ) a ≤ Y / ((2 : ℝ) ^ (n + 2) * lam) := by
  have hperp := (Gperp_loewner_bounds hn Δ hdiag a).2
  rw [quadForm_sub, quadForm_const, hsum] at hperp
  simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, sub_zero] at hperp
  have hk_le : quadForm (Kmat Δ) a ≤ Y / lam := (le_div_iff₀' hlam).mpr hrkhs
  calc
    quadForm (Gperp Δ) a ≤ (1 / (2 : ℝ) ^ (n + 2)) * quadForm (Kmat Δ) a := hperp
    _ ≤ (1 / (2 : ℝ) ^ (n + 2)) * (Y / lam) :=
      mul_le_mul_of_nonneg_left hk_le (by positivity)
    _ = Y / ((2 : ℝ) ^ (n + 2) * lam) := by ring

end IQPScaleExpansion
