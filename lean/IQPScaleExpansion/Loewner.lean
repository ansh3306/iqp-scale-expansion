/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.Graphs
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Tactic

/-!
# Structure of `G_∞` and RKHS-Norm Bound (Proposition 4.4)

Formalizes `prop:loewner` for `β > 0` and `n ≥ 2`:
1. `m(z, w) = 2^{n - |N[D(z, w)]|}`, `m(z, z) = 2^n`, and `m(z, w) ≤ 2^{n - 2}` for `z ≠ w`.
2. `G_∞ = 4^{-n} 11ᵀ + G_⊥` with `0 ⪯ G_⊥ ⪯ 2^{-(n+2)} (K - 2^{-n} 11ᵀ)` and
   `K - 2^{-n} 11ᵀ ⪰ 0` (in the symmetric positive-semidefinite Loewner order).
3. `aᵀ G_∞ a = c_a^2 + aᵀ G_⊥ a ≤ 2^{-n} (aᵀ K a)` and `c_a^2 ≤ 2^{-n} (aᵀ K a)`.
-/

public section

namespace IQPScaleExpansion

/-- Nearest-neighbour path graph `P_n` on `Fin n`. -/
@[expose] def pathGraph (n : ℕ) : SimpleGraph (Fin n) :=
  SimpleGraph.fromRel (fun i j : Fin n => i.val + 1 = j.val)

lemma pathGraph_adj_iff {n : ℕ} (i j : Fin n) :
    (pathGraph n).Adj i j ↔ i.val + 1 = j.val ∨ j.val + 1 = i.val := by
  simp only [pathGraph, SimpleGraph.fromRel_adj]
  constructor
  · exact And.right
  · intro h
    exact ⟨fun heq => by subst heq; omega, h⟩

/-- Disagreement set `D(z, w) = {j : z_j ≠ w_j}`. -/
@[expose] def diffSet {n : ℕ} (z w : Fin n → Bool) : Finset (Fin n) :=
  Finset.univ.filter (fun j => z j ≠ w j)

/-- Closed neighbourhood `N[D]` of `D` on the path graph `P_n`. -/
@[expose] def closedNbhd {n : ℕ} (D : Finset (Fin n)) : Finset (Fin n) :=
  Finset.univ.filter (fun j => j ∈ D ∨ ∃ i ∈ D, i.val + 1 = j.val ∨ j.val + 1 = i.val)

/-- Pairs `(p, q)` such that `(z, w, p, q) ∈ 𝒬_0(P_n)`. -/
@[expose] def MultPair {n : ℕ} (z w : Fin n → Bool) : Type :=
  {pq : (Fin n → Bool) × (Fin n → Bool) //
    (∀ j, linZero (z j, w j, pq.1 j, pq.2 j)) ∧
    (∀ i j, (pathGraph n).Adj i j →
      quadZero (z i, w i, pq.1 i, pq.2 i) (z j, w j, pq.1 j, pq.2 j))}

/-- Multiplicity `m(z, w) = #{(p, q) : (z, w, p, q) ∈ 𝒬_0(P_n)}`. -/
@[expose] noncomputable def mult {n : ℕ} (z w : Fin n → Bool) : ℕ :=
  Nat.card (MultPair z w)

private lemma linZero_diff {a b c d : Bool} (h : linZero (a, b, c, d)) (hab : a ≠ b) :
    c = !a ∧ d = a := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all [linZero, spinVal]

private lemma linZero_eq {a b c d : Bool} (h : linZero (a, b, c, d)) (hab : a = b) :
    c = d := by
  cases a <;> cases b <;> cases c <;> cases d <;> simp_all [linZero, spinVal]

private lemma quadZero_diff_eq {a₁ a₂ c₂ : Bool}
    (h : quadZero (a₁, !a₁, !a₁, a₁) (a₂, a₂, c₂, c₂)) : c₂ = a₂ := by
  cases a₁ <;> cases a₂ <;> cases c₂ <;> simp_all [quadZero, spinVal]

private lemma linZero_inv_diff (a : Bool) : linZero (a, !a, !a, a) := by
  cases a <;> (unfold linZero spinVal; decide)

private lemma linZero_inv_eq (a c : Bool) : linZero (a, a, c, c) := by
  cases a <;> cases c <;> (unfold linZero spinVal; decide)

private lemma quadZero_inv_dd (a₁ a₂ : Bool) :
    quadZero (a₁, !a₁, !a₁, a₁) (a₂, !a₂, !a₂, a₂) := by
  cases a₁ <;> cases a₂ <;> (unfold quadZero spinVal; decide)

private lemma quadZero_inv_de (a₁ a₂ : Bool) :
    quadZero (a₁, !a₁, !a₁, a₁) (a₂, a₂, a₂, a₂) := by
  cases a₁ <;> cases a₂ <;> (unfold quadZero spinVal; decide)

private lemma quadZero_inv_ed (a₁ a₂ : Bool) :
    quadZero (a₁, a₁, a₁, a₁) (a₂, !a₂, !a₂, a₂) := by
  cases a₁ <;> cases a₂ <;> (unfold quadZero spinVal; decide)

private lemma quadZero_inv_ee (a₁ a₂ c₁ c₂ : Bool) :
    quadZero (a₁, a₁, c₁, c₁) (a₂, a₂, c₂, c₂) := by
  cases a₁ <;> cases a₂ <;> cases c₁ <;> cases c₂ <;> (unfold quadZero spinVal; decide)

private lemma bool_ne_iff_eq_not (a b : Bool) : a ≠ b ↔ b = !a := by
  cases a <;> cases b <;> decide

private lemma subset_closedNbhd {n : ℕ} (D : Finset (Fin n)) : D ⊆ closedNbhd D := by
  intro j hj
  simp [closedNbhd, hj]

private def multEquiv {n : ℕ} (z w : Fin n → Bool) :
    MultPair z w ≃ ({j : Fin n // j ∉ closedNbhd (diffSet z w)} → Bool) where
  toFun x j := x.1.1 j.1
  invFun f :=
    ⟨(fun j =>
        if j ∈ diffSet z w then !z j
        else if hj : j ∈ closedNbhd (diffSet z w) then z j
        else f ⟨j, hj⟩,
      fun j =>
        if hj : j ∈ closedNbhd (diffSet z w) then z j
        else f ⟨j, hj⟩),
      ⟨by
        intro j
        by_cases hj : j ∈ diffSet z w
        · have hnd : j ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hj
          have hw : w j = !z j := (bool_ne_iff_eq_not _ _).mp (Finset.mem_filter.mp hj).2
          simp only [hj, hnd, ↓reduceIte, ↓reduceDIte, hw]
          exact linZero_inv_diff (z j)
        · have hw : w j = z j := by
            have h := (Finset.mem_filter.not.mp hj)
            push Not at h
            exact (h (Finset.mem_univ j)).symm
          by_cases hnd : j ∈ closedNbhd (diffSet z w)
          · simp only [hj, hnd, ↓reduceIte, ↓reduceDIte, hw]
            exact linZero_inv_eq (z j) (z j)
          · simp only [hj, hnd, ↓reduceIte, ↓reduceDIte, hw]
            exact linZero_inv_eq (z j) (f ⟨j, hnd⟩),
       by
        intro i j hij
        have hadj : i.val + 1 = j.val ∨ j.val + 1 = i.val := (pathGraph_adj_iff i j).mp hij
        by_cases hi : i ∈ diffSet z w
        · have hind : i ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hi
          have hwi : w i = !z i := (bool_ne_iff_eq_not _ _).mp (Finset.mem_filter.mp hi).2
          by_cases hj : j ∈ diffSet z w
          · have hjnd : j ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hj
            have hwj : w j = !z j := (bool_ne_iff_eq_not _ _).mp (Finset.mem_filter.mp hj).2
            simp only [hi, hj, hind, hjnd, ↓reduceIte, ↓reduceDIte, hwi, hwj]
            exact quadZero_inv_dd (z i) (z j)
          · have hjnd : j ∈ closedNbhd (diffSet z w) := by
              simp only [closedNbhd, Finset.mem_filter, Finset.mem_univ, true_and]
              exact Or.inr ⟨i, hi, hadj⟩
            have hwj : w j = z j := by
              have h := (Finset.mem_filter.not.mp hj)
              push Not at h
              exact (h (Finset.mem_univ j)).symm
            simp only [hi, hj, hind, hjnd, ↓reduceIte, ↓reduceDIte, hwi, hwj]
            exact quadZero_inv_de (z i) (z j)
        · have hwi : w i = z i := by
            have h := (Finset.mem_filter.not.mp hi)
            push Not at h
            exact (h (Finset.mem_univ i)).symm
          by_cases hj : j ∈ diffSet z w
          · have hjnd : j ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hj
            have hind : i ∈ closedNbhd (diffSet z w) := by
              simp only [closedNbhd, Finset.mem_filter, Finset.mem_univ, true_and]
              exact Or.inr ⟨j, hj, hadj.symm⟩
            have hwj : w j = !z j := (bool_ne_iff_eq_not _ _).mp (Finset.mem_filter.mp hj).2
            simp only [hi, hj, hind, hjnd, ↓reduceIte, ↓reduceDIte, hwi, hwj]
            exact quadZero_inv_ed (z i) (z j)
          · have hwj : w j = z j := by
              have h := (Finset.mem_filter.not.mp hj)
              push Not at h
              exact (h (Finset.mem_univ j)).symm
            simp only [hi, hj, ↓reduceIte, hwi, hwj]
            exact quadZero_inv_ee (z i) (z j) _ _⟩⟩
  left_inv x := by
    rcases x with ⟨⟨p, q⟩, hlin, hquad⟩
    apply Subtype.ext
    apply Prod.ext
    · funext j
      by_cases hj : j ∈ diffSet z w
      · have hne : z j ≠ w j := (Finset.mem_filter.mp hj).2
        simp only [hj, ↓reduceIte]
        exact (linZero_diff (hlin j) hne).1.symm
      · have heq : z j = w j := by
          have h := Finset.mem_filter.not.mp hj
          push Not at h
          exact h (Finset.mem_univ j)
        have hpq : p j = q j := linZero_eq (hlin j) heq
        by_cases hnd : j ∈ closedNbhd (diffSet z w)
        · simp only [hj, hnd, ↓reduceIte, ↓reduceDIte]
          have hex : ∃ i ∈ diffSet z w, i.val + 1 = j.val ∨ j.val + 1 = i.val := by
            have h := (Finset.mem_filter.mp hnd).2
            exact h.resolve_left hj
          rcases hex with ⟨i, hi, hadj⟩
          have hnei : z i ≠ w i := (Finset.mem_filter.mp hi).2
          have hwi : w i = !z i := (bool_ne_iff_eq_not _ _).mp hnei
          have hpqi := linZero_diff (hlin i) hnei
          have hqij := hquad i j ((pathGraph_adj_iff i j).mpr hadj)
          dsimp only at hpqi hqij
          rw [hwi, hpqi.1, hpqi.2, ← heq, ← hpq] at hqij
          exact (quadZero_diff_eq hqij).symm
        · simp only [hj, hnd, ↓reduceIte, ↓reduceDIte]
    · funext j
      by_cases hj : j ∈ diffSet z w
      · have hnd : j ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hj
        have hne : z j ≠ w j := (Finset.mem_filter.mp hj).2
        simp only [hnd, ↓reduceDIte]
        exact (linZero_diff (hlin j) hne).2.symm
      · have heq : z j = w j := by
          have h := Finset.mem_filter.not.mp hj
          push Not at h
          exact h (Finset.mem_univ j)
        have hpq : p j = q j := linZero_eq (hlin j) heq
        by_cases hnd : j ∈ closedNbhd (diffSet z w)
        · simp only [hnd, ↓reduceDIte]
          have hex : ∃ i ∈ diffSet z w, i.val + 1 = j.val ∨ j.val + 1 = i.val := by
            have h := (Finset.mem_filter.mp hnd).2
            exact h.resolve_left hj
          rcases hex with ⟨i, hi, hadj⟩
          have hnei : z i ≠ w i := (Finset.mem_filter.mp hi).2
          have hwi : w i = !z i := (bool_ne_iff_eq_not _ _).mp hnei
          have hpqi := linZero_diff (hlin i) hnei
          have hqij := hquad i j ((pathGraph_adj_iff i j).mpr hadj)
          dsimp only at hpqi hqij
          rw [hwi, hpqi.1, hpqi.2, ← heq, ← hpq] at hqij
          rw [← hpq]
          exact (quadZero_diff_eq hqij).symm
        · simp only [hnd, ↓reduceDIte]
          exact hpq
  right_inv f := by
    funext ⟨j, hnd⟩
    have hj : j ∉ diffSet z w := fun h => hnd (subset_closedNbhd _ h)
    simp only [hj, hnd, ↓reduceIte, ↓reduceDIte]

/-- Proposition 4.4(1a): Exact multiplicity `m(z, w) = 2^{n - |N[D(z, w)]|}`. -/
theorem mult_eq {n : ℕ} (z w : Fin n → Bool) :
    mult z w = 2 ^ (n - (closedNbhd (diffSet z w)).card) := by
  unfold mult
  rw [Nat.card_congr (multEquiv z w), Nat.card_fun, Nat.card_eq_fintype_card,
      Nat.card_eq_fintype_card, Fintype.card_bool]
  congr 1
  rw [Fintype.card_subtype]
  have h := Finset.card_filter_add_card_filter_not (s := Finset.univ)
    (p := fun j : Fin n => j ∈ closedNbhd (diffSet z w))
  simp only [Finset.filter_mem_eq_inter, Finset.univ_inter, Finset.card_univ,
    Fintype.card_fin] at h
  omega

/-- Proposition 4.4(1b): Diagonal multiplicity `m(z, z) = 2^n`. -/
theorem mult_diag {n : ℕ} (z : Fin n → Bool) : mult z z = 2 ^ n := by
  rw [mult_eq]
  have hD : diffSet z z = ∅ := by ext j; simp [diffSet]
  have hND : closedNbhd (diffSet z z) = ∅ := by ext j; simp [hD, closedNbhd]
  simp [hND]

/-- Proposition 4.4(1c): Off-diagonal multiplicity bound `m(z, w) ≤ 2^{n - 2}` for `n ≥ 2`. -/
theorem mult_offdiag_le {n : ℕ} (hn : 2 ≤ n) {z w : Fin n → Bool} (hzw : z ≠ w) :
    mult z w ≤ 2 ^ (n - 2) := by
  rw [mult_eq]
  refine Nat.pow_le_pow_right (by omega) ?_
  have hex : ∃ i : Fin n, z i ≠ w i := by
    by_contra h
    push Not at h
    exact hzw (funext h)
  rcases hex with ⟨i, hi⟩
  have hiD : i ∈ diffSet z w := Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩
  obtain ⟨k, hki, hadj⟩ : ∃ k : Fin n, k ≠ i ∧ (i.val + 1 = k.val ∨ k.val + 1 = i.val) := by
    by_cases h : i.val + 1 < n
    · refine ⟨⟨i.val + 1, h⟩, ?_, Or.inl rfl⟩
      intro heq
      have hval : i.val + 1 = i.val := congrArg Fin.val heq
      omega
    · refine ⟨⟨i.val - 1, by omega⟩, ?_, Or.inr (by dsimp; omega)⟩
      intro heq
      have hval : i.val - 1 = i.val := congrArg Fin.val heq
      omega
  have hiND : i ∈ closedNbhd (diffSet z w) := subset_closedNbhd _ hiD
  have hkND : k ∈ closedNbhd (diffSet z w) := by
    simp only [closedNbhd, Finset.mem_filter, Finset.mem_univ, true_and]
    exact Or.inr ⟨i, hiD, hadj⟩
  have hsub : ({i, k} : Finset (Fin n)) ⊆ closedNbhd (diffSet z w) := by
    intro x hx
    simp only [Finset.mem_insert, Finset.mem_singleton] at hx
    rcases hx with rfl | rfl <;> assumption
  have hcard : 2 ≤ (closedNbhd (diffSet z w)).card := by
    calc
      2 = ({i, k} : Finset (Fin n)).card := (Finset.card_pair hki.symm).symm
      _ ≤ (closedNbhd (diffSet z w)).card := Finset.card_le_card hsub
  omega

/-- Quadratic form `aᵀ M a = ∑_i ∑_j a_i M_{ij} a_j`. -/
@[expose] noncomputable def quadForm {N : ℕ} (M : Fin N → Fin N → ℝ) (a : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, ∑ j : Fin N, a i * M i j * a j

/-- Limit Gram matrix `G_∞(x_i, x_j)` for a phase map `Δ_{z,w}(x_i)`. -/
@[expose] noncomputable def Ginf {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ) (i j : Fin N) : ℝ :=
  (1 / (16 : ℝ) ^ n) *
    ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, (mult z w : ℝ) * Real.cos (Δ z w i - Δ z w j)

/-- Off-diagonal part `G_⊥(x_i, x_j)` of `G_∞`. -/
@[expose] noncomputable def Gperp {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ) (i j : Fin N) : ℝ :=
  (1 / (16 : ℝ) ^ n) *
    ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
      (if z ≠ w then (mult z w : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j)

/-- IQP Gram matrix `K(x_i, x_j)`. -/
@[expose] noncomputable def Kmat {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ) (i j : Fin N) : ℝ :=
  (1 / (4 : ℝ) ^ n) *
    ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, Real.cos (Δ z w i - Δ z w j)

private lemma quadForm_cosDiff {N : ℕ} (θ a : Fin N → ℝ) :
    quadForm (fun i j => Real.cos (θ i - θ j)) a =
      (∑ i : Fin N, a i * Real.cos (θ i)) ^ 2 +
      (∑ i : Fin N, a i * Real.sin (θ i)) ^ 2 := by
  unfold quadForm
  have h1 :
      ∑ i : Fin N, ∑ j : Fin N, a i * Real.cos (θ i - θ j) * a j =
        ∑ i : Fin N, ∑ j : Fin N,
          ((a i * Real.cos (θ i)) * (a j * Real.cos (θ j)) +
           (a i * Real.sin (θ i)) * (a j * Real.sin (θ j))) := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    rw [Real.cos_sub]
    ring
  rw [h1]
  simp only [Finset.sum_add_distrib]
  congr 1 <;>
  · rw [sq, Finset.sum_mul]
    simp_rw [Finset.mul_sum]

private lemma quadForm_cosDiff_nonneg {N : ℕ} (θ a : Fin N → ℝ) :
    0 ≤ quadForm (fun i j => Real.cos (θ i - θ j)) a := by
  rw [quadForm_cosDiff]
  positivity

private lemma quadForm_weighted_sum {n N : ℕ}
    (c : ℝ) (wt : (Fin n → Bool) → (Fin n → Bool) → ℝ)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ) (a : Fin N → ℝ) :
    quadForm (fun i j => c * ∑ z, ∑ w, wt z w * Real.cos (Δ z w i - Δ z w j)) a =
      c * ∑ z, ∑ w, wt z w * quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a := by
  unfold quadForm
  have hstep :
      ∀ i j : Fin N,
        a i * (c * ∑ z, ∑ w, wt z w * Real.cos (Δ z w i - Δ z w j)) * a j =
          c * ∑ z, ∑ w, wt z w * (a i * Real.cos (Δ z w i - Δ z w j) * a j) := by
    intro i j
    rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
    simp only [Finset.mul_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun w _ => ?_
    ring
  simp_rw [hstep, ← Finset.mul_sum]
  congr 1
  let F : Fin N → Fin N → (Fin n → Bool) → (Fin n → Bool) → ℝ :=
    fun i j z w => wt z w * (a i * Real.cos (Δ z w i - Δ z w j) * a j)
  calc
    ∑ i : Fin N, ∑ j : Fin N, ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, F i j z w
        = ∑ i : Fin N, ∑ z : Fin n → Bool, ∑ j : Fin N, ∑ w : Fin n → Bool, F i j z w := by
          refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ z : Fin n → Bool, ∑ i : Fin N, ∑ j : Fin N, ∑ w : Fin n → Bool, F i j z w :=
          Finset.sum_comm
    _ = ∑ z : Fin n → Bool, ∑ i : Fin N, ∑ w : Fin n → Bool, ∑ j : Fin N, F i j z w := by
          refine Finset.sum_congr rfl fun z _ =>
            Finset.sum_congr rfl fun i _ => Finset.sum_comm
    _ = ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, ∑ i : Fin N, ∑ j : Fin N, F i j z w := by
          refine Finset.sum_congr rfl fun z _ => Finset.sum_comm
    _ = ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
          wt z w * ∑ i : Fin N, ∑ j : Fin N, a i * Real.cos (Δ z w i - Δ z w j) * a j := by
          refine Finset.sum_congr rfl fun z _ => Finset.sum_congr rfl fun w _ => ?_
          simp only [F, ← Finset.mul_sum]

lemma quadForm_const {N : ℕ} (c : ℝ) (a : Fin N → ℝ) :
    quadForm (fun _ _ => c) a = c * (∑ i : Fin N, a i) ^ 2 := by
  unfold quadForm
  rw [sq, Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

lemma quadForm_add {N : ℕ} (M₁ M₂ : Fin N → Fin N → ℝ) (a : Fin N → ℝ) :
    quadForm (fun i j => M₁ i j + M₂ i j) a = quadForm M₁ a + quadForm M₂ a := by
  unfold quadForm
  have h : ∀ i j : Fin N, a i * (M₁ i j + M₂ i j) * a j =
      a i * M₁ i j * a j + a i * M₂ i j * a j := fun i j => by ring
  simp_rw [h, Finset.sum_add_distrib]

lemma quadForm_sub {N : ℕ} (M₁ M₂ : Fin N → Fin N → ℝ) (a : Fin N → ℝ) :
    quadForm (fun i j => M₁ i j - M₂ i j) a = quadForm M₁ a - quadForm M₂ a := by
  unfold quadForm
  have h : ∀ i j : Fin N, a i * (M₁ i j - M₂ i j) * a j =
      a i * M₁ i j * a j - a i * M₂ i j * a j := fun i j => by ring
  simp_rw [h, Finset.sum_sub_distrib]

private lemma card_spin_fun (n : ℕ) : (Finset.univ : Finset (Fin n → Bool)).card = 2 ^ n := by
  rw [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

/-- Proposition 4.4(2a): Exact decomposition `G_∞ = 4^{-n} 11ᵀ + G_⊥`. -/
theorem Ginf_eq_rankOne_add_Gperp {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (i j : Fin N) :
    Ginf Δ i j = 1 / (4 : ℝ) ^ n + Gperp Δ i j := by
  unfold Ginf Gperp
  have hsplit :
      ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, (mult z w : ℝ) * Real.cos (Δ z w i - Δ z w j) =
        (4 : ℝ) ^ n +
          ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
            (if z ≠ w then (mult z w : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j) := by
    have hinner :
        ∀ z : Fin n → Bool,
          ∑ w : Fin n → Bool, (mult z w : ℝ) * Real.cos (Δ z w i - Δ z w j) =
            (2 : ℝ) ^ n +
              ∑ w : Fin n → Bool,
                (if z ≠ w then (mult z w : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j) := by
      intro z
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ z)]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ z)]
      simp only [ne_eq, not_true_eq_false, ↓reduceIte, zero_add, hdiag, sub_self,
        Real.cos_zero, mul_one, mult_diag, Nat.cast_pow, Nat.cast_ofNat]
      congr 1
      refine Finset.sum_congr rfl fun w hw => ?_
      have hzw : z ≠ w := (Finset.ne_of_mem_erase hw).symm
      simp [hzw]
    simp_rw [hinner, Finset.sum_add_distrib, Finset.sum_const, card_spin_fun, nsmul_eq_mul,
      Nat.cast_pow, Nat.cast_ofNat]
    congr 1
    rw [← mul_pow]
    norm_num
  rw [hsplit, mul_add]
  congr 1
  have h16 : (16 : ℝ) ^ n = (4 : ℝ) ^ n * (4 : ℝ) ^ n := by rw [← mul_pow]; norm_num
  have h4ne : (4 : ℝ) ^ n ≠ 0 := by positivity
  rw [h16]
  field_simp [h4ne]

/-- Decomposition `K - 2^{-n} 11ᵀ` as the off-diagonal phase sum. -/
private lemma Kmat_sub_rankOne {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (i j : Fin N) :
    Kmat Δ i j - 1 / (2 : ℝ) ^ n =
      (1 / (4 : ℝ) ^ n) *
        ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
          (if z ≠ w then (1 : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j) := by
  unfold Kmat
  have hsplit :
      ∑ z : Fin n → Bool, ∑ w : Fin n → Bool, Real.cos (Δ z w i - Δ z w j) =
        (2 : ℝ) ^ n +
          ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
            (if z ≠ w then (1 : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j) := by
    have hinner :
        ∀ z : Fin n → Bool,
          ∑ w : Fin n → Bool, Real.cos (Δ z w i - Δ z w j) =
            1 + ∑ w : Fin n → Bool,
              (if z ≠ w then (1 : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j) := by
      intro z
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ z)]
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ z)]
      simp only [ne_eq, not_true_eq_false, ↓reduceIte, zero_mul, zero_add, hdiag, sub_self,
        Real.cos_zero]
      congr 1
      refine Finset.sum_congr rfl fun w hw => ?_
      have hzw : z ≠ w := (Finset.ne_of_mem_erase hw).symm
      simp [hzw]
    simp_rw [hinner, Finset.sum_add_distrib, Finset.sum_const, card_spin_fun, nsmul_eq_mul,
      Nat.cast_pow, Nat.cast_ofNat, mul_one]
  rw [hsplit, mul_add]
  have h4 : (4 : ℝ) ^ n = (2 : ℝ) ^ n * (2 : ℝ) ^ n := by rw [← mul_pow]; norm_num
  have h2ne : (2 : ℝ) ^ n ≠ 0 := by positivity
  have hterm : (1 / (4 : ℝ) ^ n) * (2 : ℝ) ^ n = 1 / (2 : ℝ) ^ n := by
    rw [h4]; field_simp [h2ne]
  linarith

/-- Proposition 4.4(2b): `K - 2^{-n} 11ᵀ ⪰ 0`. -/
theorem Kmat_sub_rankOne_psd {n N : ℕ}
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (a : Fin N → ℝ) :
    0 ≤ quadForm (fun i j => Kmat Δ i j - 1 / (2 : ℝ) ^ n) a := by
  have heq : (fun i j => Kmat Δ i j - 1 / (2 : ℝ) ^ n) =
      (fun i j => (1 / (4 : ℝ) ^ n) *
        ∑ z, ∑ w, (if z ≠ w then (1 : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j)) := by
    funext i j; exact Kmat_sub_rankOne Δ hdiag i j
  rw [heq, quadForm_weighted_sum]
  refine mul_nonneg (by positivity) (Finset.sum_nonneg fun z _ => Finset.sum_nonneg fun w _ => ?_)
  split_ifs
  · exact mul_nonneg zero_le_one (quadForm_cosDiff_nonneg _ _)
  · simp

/-- Proposition 4.4(2c): `0 ⪯ G_⊥ ⪯ 2^{-(n+2)} (K - 2^{-n} 11ᵀ)` for `n ≥ 2`. -/
theorem Gperp_loewner_bounds {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (a : Fin N → ℝ) :
    0 ≤ quadForm (Gperp Δ) a ∧
      quadForm (Gperp Δ) a ≤
        (1 / (2 : ℝ) ^ (n + 2)) * quadForm (fun i j => Kmat Δ i j - 1 / (2 : ℝ) ^ n) a := by
  have hK : (fun i j => Kmat Δ i j - 1 / (2 : ℝ) ^ n) =
      (fun i j => (1 / (4 : ℝ) ^ n) *
        ∑ z, ∑ w, (if z ≠ w then (1 : ℝ) else 0) * Real.cos (Δ z w i - Δ z w j)) := by
    funext i j; exact Kmat_sub_rankOne Δ hdiag i j
  constructor
  · unfold Gperp
    rw [quadForm_weighted_sum]
    refine mul_nonneg (by positivity) (Finset.sum_nonneg fun z _ => Finset.sum_nonneg fun w _ => ?_)
    split_ifs with hzw
    · exact mul_nonneg (Nat.cast_nonneg _) (quadForm_cosDiff_nonneg _ _)
    · simp
  · unfold Gperp
    rw [hK, quadForm_weighted_sum, quadForm_weighted_sum]
    have hsum :
        ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
          (if z ≠ w then (mult z w : ℝ) else 0) *
            quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a ≤
        ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
          (2 : ℝ) ^ (n - 2) *
            ((if z ≠ w then (1 : ℝ) else 0) *
              quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a) := by
      refine Finset.sum_le_sum fun z _ => Finset.sum_le_sum fun w _ => ?_
      split_ifs with hzw
      · rw [one_mul]
        have hm : (mult z w : ℝ) ≤ (2 : ℝ) ^ (n - 2) := by
          exact_mod_cast mult_offdiag_le hn hzw
        exact mul_le_mul_of_nonneg_right hm (quadForm_cosDiff_nonneg _ _)
      · simp
    simp_rw [← Finset.mul_sum] at hsum
    have hcoeff :
        (1 / (16 : ℝ) ^ n) * (2 : ℝ) ^ (n - 2) =
          (1 / (2 : ℝ) ^ (n + 2)) * (1 / (4 : ℝ) ^ n) := by
      have h16 : (16 : ℝ) ^ n = (2 : ℝ) ^ (4 * n) := by
        rw [show (16 : ℝ) = (2 : ℝ) ^ 4 by norm_num, ← pow_mul]
      have h4 : (4 : ℝ) ^ n = (2 : ℝ) ^ (2 * n) := by
        rw [show (4 : ℝ) = (2 : ℝ) ^ 2 by norm_num, ← pow_mul]
      rw [h16, h4]
      have h2ne : (2 : ℝ) ≠ 0 := by norm_num
      field_simp [pow_ne_zero _ h2ne]
      rw [← pow_add, ← pow_add]
      congr 1
      omega
    calc
      (1 / (16 : ℝ) ^ n) *
          ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
            (if z ≠ w then (mult z w : ℝ) else 0) *
              quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a
          ≤ (1 / (16 : ℝ) ^ n) *
              ((2 : ℝ) ^ (n - 2) *
                ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
                  (if z ≠ w then (1 : ℝ) else 0) *
                    quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
      _ = ((1 / (16 : ℝ) ^ n) * (2 : ℝ) ^ (n - 2)) *
            ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
              (if z ≠ w then (1 : ℝ) else 0) *
                quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a := by ring
      _ = (1 / (2 : ℝ) ^ (n + 2)) *
            ((1 / (4 : ℝ) ^ n) *
              ∑ z : Fin n → Bool, ∑ w : Fin n → Bool,
                (if z ≠ w then (1 : ℝ) else 0) *
                  quadForm (fun i j => Real.cos (Δ z w i - Δ z w j)) a) := by
        rw [hcoeff]; ring

/-- Proposition 4.4(3): Exact decomposition `aᵀ G_∞ a = c_a^2 + aᵀ G_⊥ a ≤ 2^{-n} ‖f_a‖_{ℋ_K}^2`
and mean bound `c_a^2 ≤ 2^{-n} ‖f_a‖_{ℋ_K}^2`. -/
theorem Ginf_rkhs_bound {n N : ℕ} (hn : 2 ≤ n)
    (Δ : (Fin n → Bool) → (Fin n → Bool) → Fin N → ℝ)
    (hdiag : ∀ z i, Δ z z i = 0) (a : Fin N → ℝ) :
    let ca := (1 / (2 : ℝ) ^ n) * ∑ i : Fin N, a i
    quadForm (Ginf Δ) a = ca ^ 2 + quadForm (Gperp Δ) a ∧
      quadForm (Ginf Δ) a ≤ (1 / (2 : ℝ) ^ n) * quadForm (Kmat Δ) a ∧
      ca ^ 2 ≤ (1 / (2 : ℝ) ^ n) * quadForm (Kmat Δ) a := by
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
  set rhoSq := quadForm (Kmat Δ) a
  set eta := (1 / (2 : ℝ) ^ n) * (∑ i : Fin N, a i) ^ 2
  have heta_le : eta ≤ rhoSq := by
    have hpsd := Kmat_sub_rankOne_psd Δ hdiag a
    rw [quadForm_sub, quadForm_const] at hpsd
    linarith
  have hca_sq : ca ^ 2 = (1 / (2 : ℝ) ^ n) * eta := by
    dsimp only [ca, eta]
    ring
  have hca_bound : ca ^ 2 ≤ (1 / (2 : ℝ) ^ n) * rhoSq := by
    rw [hca_sq]
    exact mul_le_mul_of_nonneg_left heta_le (by positivity)
  have hperp := (Gperp_loewner_bounds hn Δ hdiag a).2
  rw [quadForm_sub, quadForm_const] at hperp
  have hpow : (1 / (2 : ℝ) ^ (n + 2)) = (1 / (2 : ℝ) ^ n) * (1 / 4) := by
    rw [pow_add]
    norm_num
    ring
  have hG_bound : quadForm (Ginf Δ) a ≤ (1 / (2 : ℝ) ^ n) * rhoSq := by
    calc
      quadForm (Ginf Δ) a = ca ^ 2 + quadForm (Gperp Δ) a := hdecomp
      _ ≤ (1 / (2 : ℝ) ^ n) * eta + (1 / (2 : ℝ) ^ (n + 2)) * (rhoSq - eta) := by
        rw [hca_sq]; linarith
      _ = (1 / (2 : ℝ) ^ n) * (rhoSq / 4 + 3 * eta / 4) := by
        rw [hpow]; ring
      _ ≤ (1 / (2 : ℝ) ^ n) * rhoSq := by
        refine mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  exact ⟨hdecomp, hG_bound, hca_bound⟩

end IQPScaleExpansion
