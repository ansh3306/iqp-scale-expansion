/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import IQPScaleExpansion.RKHS
public import Mathlib.Combinatorics.SimpleGraph.Connectivity.Connected
public import Mathlib.SetTheory.Cardinal.Finite
public import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Stationary-Set Count for General Graphs (Proposition 3.5)

Formalizes `prop:graphs`: for any simple graph `G` on `Fin n`,
`|Q_0(G)| = 2^n * ∑ U, 2^{κ(G[U])}`,
edge monotonicity `G ≤ G' → |Q_0(G')| ≤ |Q_0(G)|`,
exact evaluations `|Q_0(⊥)| = 6^n` and `|Q_0(⊤)| = 2 * 4^n - 2^n`,
and the general bounds `2 * 4^n - 2^n ≤ |Q_0(G)| ≤ 6^n`.
-/

public section

namespace IQPScaleExpansion

/-- The three linear-stationarity classes `𝒞_0`, `𝒞_A`, `𝒞_B` for a site tuple. -/
inductive SiteClass
  | zero
  | A
  | B
  deriving DecidableEq

instance : Fintype SiteClass where
  elems := {.zero, .A, .B}
  complete := by intro x; cases x <;> simp

/-- Linear stationarity condition at a single site: `z - w + p - q = 0`. -/
@[expose] def linZero (t : Bool × Bool × Bool × Bool) : Prop :=
  spinVal t.1 - spinVal t.2.1 + spinVal t.2.2.1 - spinVal t.2.2.2 = 0

/-- Quadratic stationarity condition on an edge `{j, k}`. -/
@[expose] def quadZero (t₁ t₂ : Bool × Bool × Bool × Bool) : Prop :=
  spinVal t₁.1 * spinVal t₂.1 - spinVal t₁.2.1 * spinVal t₂.2.1 +
    spinVal t₁.2.2.1 * spinVal t₂.2.2.1 - spinVal t₁.2.2.2 * spinVal t₂.2.2.2 = 0

/-- The stationary set `𝒬_0(G)` of 4-tuples `(z, w, p, q)` on `Fin n`. -/
@[expose] def Q0 {n : ℕ} (G : SimpleGraph (Fin n)) : Type :=
  {t : Fin n → Bool × Bool × Bool × Bool //
    (∀ j, linZero (t j)) ∧ (∀ i j, G.Adj i j → quadZero (t i) (t j))}

instance {n : ℕ} (G : SimpleGraph (Fin n)) : Finite (Q0 G) :=
  Subtype.finite

/-- Decode `(class, sign)` to a site 4-tuple `(z_j, w_j, p_j, q_j)`. -/
@[expose] def decodeSite (c : SiteClass) (s : Bool) : Bool × Bool × Bool × Bool :=
  match c with
  | .zero => (s, s, s, s)
  | .A    => (s, s, !s, !s)
  | .B    => (s, !s, !s, s)

/-- Encode a site 4-tuple into `(class, sign)`. -/
@[expose] def encodeSite (t : Bool × Bool × Bool × Bool) : SiteClass × Bool :=
  if t.1 = t.2.1 then
    if t.1 = t.2.2.1 then (.zero, t.1) else (.A, t.1)
  else
    (.B, t.1)

/-- Admissible class assignment `τ : Fin n → {0, A, B}` (no `{A, B}` edges). -/
@[expose] def AdmissibleClass {n : ℕ} (G : SimpleGraph (Fin n)) (τ : Fin n → SiteClass) : Prop :=
  ∀ i j, G.Adj i j → ¬ ((τ i = .A ∧ τ j = .B) ∨ (τ i = .B ∧ τ j = .A))

/-- Support `U = {j : τ(j) ≠ 0}` of a class assignment. -/
@[expose] def classSupport {n : ℕ} (τ : Fin n → SiteClass) : Finset (Fin n) :=
  Finset.univ.filter (fun j => τ j ≠ .zero)

/-- Number of connected components `κ(G[U])` of the induced subgraph `G[U]`. -/
@[expose] noncomputable def kappa {n : ℕ} (G : SimpleGraph (Fin n)) (U : Finset (Fin n)) : ℕ :=
  Nat.card (G.induce (U : Set (Fin n))).ConnectedComponent

private lemma linZero_decode (c : SiteClass) (s : Bool) : linZero (decodeSite c s) := by
  cases c <;> cases s <;> (unfold linZero decodeSite spinVal; decide)

private lemma encode_decode (c : SiteClass) (s : Bool) : encodeSite (decodeSite c s) = (c, s) := by
  cases c <;> cases s <;> decide

private lemma decode_encode_of_linZero (t : Bool × Bool × Bool × Bool) (h : linZero t) :
    decodeSite (encodeSite t).1 (encodeSite t).2 = t := by
  rcases t with ⟨z, w, p, q⟩
  cases z <;> cases w <;> cases p <;> cases q <;>
    simp_all [linZero, spinVal, encodeSite, decodeSite]

private lemma quadZero_decode_iff (c₁ c₂ : SiteClass) (s₁ s₂ : Bool) :
    quadZero (decodeSite c₁ s₁) (decodeSite c₂ s₂) ↔
      ¬ ((c₁ = .A ∧ c₂ = .B) ∨ (c₁ = .B ∧ c₂ = .A)) := by
  cases c₁ <;> cases c₂ <;> cases s₁ <;> cases s₂ <;>
    (unfold quadZero decodeSite spinVal; decide)

/-- Factoring `𝒬_0(G)` into `2^n` free signs and admissible class maps. -/
private def q0Equiv {n : ℕ} (G : SimpleGraph (Fin n)) :
    Q0 G ≃ (Fin n → Bool) × {τ : Fin n → SiteClass // AdmissibleClass G τ} where
  toFun x :=
    (fun j => (encodeSite (x.1 j)).2,
      ⟨fun j => (encodeSite (x.1 j)).1, by
        intro i j hij
        have hq := x.2.2 i j hij
        rw [← decode_encode_of_linZero (x.1 i) (x.2.1 i),
            ← decode_encode_of_linZero (x.1 j) (x.2.1 j)] at hq
        exact (quadZero_decode_iff _ _ _ _).mp hq⟩)
  invFun y :=
    ⟨fun j => decodeSite (y.2.1 j) (y.1 j),
      ⟨fun j => linZero_decode _ _, fun i j hij =>
        (quadZero_decode_iff _ _ _ _).mpr (y.2.2 i j hij)⟩⟩
  left_inv x := by
    apply Subtype.ext
    funext j
    exact decode_encode_of_linZero (x.1 j) (x.2.1 j)
  right_inv y := by
    rcases y with ⟨s, ⟨τ, hτ⟩⟩
    apply Prod.ext
    · funext j
      exact congrArg Prod.snd (encode_decode (τ j) (s j))
    · apply Subtype.ext
      funext j
      exact congrArg Prod.fst (encode_decode (τ j) (s j))

private lemma card_Q0_factor {n : ℕ} (G : SimpleGraph (Fin n)) :
    Nat.card (Q0 G) = 2 ^ n * Nat.card {τ : Fin n → SiteClass // AdmissibleClass G τ} := by
  rw [Nat.card_congr (q0Equiv G), Nat.card_prod, Nat.card_fun,
      Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_bool, Fintype.card_fin]

private lemma const_of_reachable {V : Type*} {H : SimpleGraph V} {c : V → Bool}
    (hc : ∀ u v, H.Adj u v → c u = c v) {u v : V} (h : H.Reachable u v) : c u = c v := by
  rcases h with ⟨p⟩
  induction p with
  | nil => rfl
  | cons hadj _ ih => exact (hc _ _ hadj).trans ih

private lemma exists_rep {V : Type*} {H : SimpleGraph V} (C : H.ConnectedComponent) :
    ∃ v : V, H.connectedComponentMk v = C :=
  SimpleGraph.ConnectedComponent.ind (fun v => ⟨v, rfl⟩) C

private noncomputable def liftToComp {V : Type*} {H : SimpleGraph V} (c : V → Bool)
    (C : H.ConnectedComponent) : Bool :=
  c (Classical.choose (exists_rep C))

private lemma liftToComp_mk {V : Type*} {H : SimpleGraph V} {c : V → Bool}
    (hc : ∀ u v, H.Adj u v → c u = c v) (v : V) :
    liftToComp (H := H) c (H.connectedComponentMk v) = c v := by
  unfold liftToComp
  have hspec := Classical.choose_spec (exists_rep (H.connectedComponentMk v))
  exact const_of_reachable hc (SimpleGraph.ConnectedComponent.eq.mp hspec)

private noncomputable def supportEquiv {n : ℕ} (G : SimpleGraph (Fin n)) (U : Finset (Fin n)) :
    {τ : Fin n → SiteClass // AdmissibleClass G τ ∧ classSupport τ = U} ≃
      ((G.induce (U : Set (Fin n))).ConnectedComponent → Bool) where
  toFun x := liftToComp (H := G.induce (U : Set (Fin n))) (fun v => decide (x.1 v.1 = .A))
  invFun f :=
    ⟨fun i =>
        if hi : i ∈ U then
          if f ((G.induce (U : Set (Fin n))).connectedComponentMk ⟨i, hi⟩) then .A else .B
        else .zero,
      ⟨by
        intro i j hij
        by_cases hi : i ∈ U
        · by_cases hj : j ∈ U
          · let H := G.induce (U : Set (Fin n))
            have hij' : H.Adj ⟨i, hi⟩ ⟨j, hj⟩ := hij
            have hcomp :
                H.connectedComponentMk ⟨i, hi⟩ = H.connectedComponentMk ⟨j, hj⟩ :=
              SimpleGraph.ConnectedComponent.eq.mpr (SimpleGraph.Adj.reachable (G := H) hij')
            simp only [hi, hj, ↓reduceDIte]
            change ¬ ((if f (H.connectedComponentMk ⟨i, hi⟩) = true then SiteClass.A else .B) = .A ∧
              (if f (H.connectedComponentMk ⟨j, hj⟩) = true then SiteClass.A else .B) = .B ∨
              (if f (H.connectedComponentMk ⟨i, hi⟩) = true then SiteClass.A else .B) = .B ∧
              (if f (H.connectedComponentMk ⟨j, hj⟩) = true then SiteClass.A else .B) = .A)
            rw [hcomp]
            cases f (H.connectedComponentMk ⟨j, hj⟩) <;> simp
          · simp [hi, hj]
        · simp [hi],
       by
        ext i
        simp only [classSupport, Finset.mem_filter, Finset.mem_univ, true_and]
        by_cases hi : i ∈ U
        · simp only [hi, ↓reduceDIte]
          split_ifs <;> simp
        · simp [hi]⟩⟩
  left_inv x := by
    rcases x with ⟨τ, hτ, hsupp⟩
    have hc : ∀ u v : ↥(U : Set (Fin n)), (G.induce (U : Set (Fin n))).Adj u v →
        decide (τ u.1 = .A) = decide (τ v.1 = .A) := by
      intro u v huv
      have hu0 : τ u.1 ≠ .zero := by
        have hu : u.1 ∈ classSupport τ := hsupp.symm ▸ u.2
        exact (Finset.mem_filter.mp hu).2
      have hv0 : τ v.1 ≠ .zero := by
        have hv : v.1 ∈ classSupport τ := hsupp.symm ▸ v.2
        exact (Finset.mem_filter.mp hv).2
      have hadj := hτ u.1 v.1 huv
      cases hu : τ u.1 <;> cases hv : τ v.1 <;> simp_all
    apply Subtype.ext
    funext i
    dsimp only
    by_cases hi : i ∈ U
    · simp only [hi, ↓reduceDIte]
      have hlift := liftToComp_mk (H := G.induce (U : Set (Fin n))) hc ⟨i, hi⟩
      simp only [hlift]
      have hi0 : τ i ≠ .zero := by
        have hm : i ∈ classSupport τ := hsupp.symm ▸ hi
        exact (Finset.mem_filter.mp hm).2
      cases hti : τ i <;> simp_all
    · simp only [hi, ↓reduceDIte]
      have hni : i ∉ classSupport τ := hsupp.symm ▸ hi
      simp only [classSupport, Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hni
      exact hni.symm
  right_inv f := by
    let H := G.induce (U : Set (Fin n))
    let c : ↥(U : Set (Fin n)) → Bool := fun v =>
      decide ((if hv : v.1 ∈ U then
          if f (H.connectedComponentMk ⟨v.1, hv⟩) then SiteClass.A else .B
        else .zero) = .A)
    have hc : ∀ u v : ↥(U : Set (Fin n)), H.Adj u v → c u = c v := by
      intro u v huv
      have hu : u.1 ∈ U := Finset.mem_coe.mp u.2
      have hv : v.1 ∈ U := Finset.mem_coe.mp v.2
      have hcomp : H.connectedComponentMk u = H.connectedComponentMk v :=
        SimpleGraph.ConnectedComponent.eq.mpr (SimpleGraph.Adj.reachable (G := H) huv)
      dsimp only [c]
      simp only [hu, hv, ↓reduceDIte]
      rw [show (⟨u.1, hu⟩ : ↥(U : Set (Fin n))) = u from rfl,
          show (⟨v.1, hv⟩ : ↥(U : Set (Fin n))) = v from rfl, hcomp]
    funext C
    refine SimpleGraph.ConnectedComponent.ind (fun v => ?_) C
    change liftToComp (H := H) c (H.connectedComponentMk v) = f (H.connectedComponentMk v)
    rw [liftToComp_mk (H := H) hc v]
    have hv : v.1 ∈ U := Finset.mem_coe.mp v.2
    dsimp only [c]
    simp only [hv, ↓reduceDIte]
    rw [show (⟨v.1, hv⟩ : ↥(U : Set (Fin n))) = v from rfl]
    cases f (H.connectedComponentMk v) <;> rfl

/-- Proposition 3.5 (main identity): `|𝒬_0(G)| = 2^n ∑_{U ⊆ [n]} 2^{κ(G[U])}`. -/
theorem card_Q0_eq {n : ℕ} (G : SimpleGraph (Fin n)) :
    Nat.card (Q0 G) = 2 ^ n * ∑ U : Finset (Fin n), 2 ^ kappa G U := by
  classical
  rw [card_Q0_factor]
  congr 1
  rw [Nat.card_eq_fintype_card]
  let e : {τ : Fin n → SiteClass // AdmissibleClass G τ} ≃
      Σ U : Finset (Fin n),
        {τ : Fin n → SiteClass // AdmissibleClass G τ ∧ classSupport τ = U} :=
    { toFun := fun x => ⟨classSupport x.1, ⟨x.1, x.2, rfl⟩⟩
      invFun := fun y => ⟨y.2.1, y.2.2.1⟩
      left_inv := fun _ => rfl
      right_inv := by rintro ⟨U, ⟨τ, hτ, rfl⟩⟩; rfl }
  rw [Fintype.card_congr e, Fintype.card_sigma]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [← Nat.card_eq_fintype_card, Nat.card_congr (supportEquiv G U), Nat.card_fun]
  have hbool : Nat.card Bool = 2 := by rw [Nat.card_eq_fintype_card]; decide
  rw [hbool]
  rfl

/-- Proposition 3.5 (edge monotonicity): adding edges cannot increase `|𝒬_0(G)|`. -/
theorem card_Q0_antitone {n : ℕ} {G G' : SimpleGraph (Fin n)} (h : G ≤ G') :
    Nat.card (Q0 G') ≤ Nat.card (Q0 G) := by
  refine Nat.card_le_card_of_injective
    (fun x => ⟨x.1, x.2.1, fun i j hij => x.2.2 i j (h hij)⟩) ?_
  intro x y hxy
  exact Subtype.ext (congrArg (Subtype.val : Q0 G → _) hxy)

/-- Proposition 3.5 (empty graph): `|𝒬_0(⊥)| = 6^n`. -/
theorem card_Q0_bot (n : ℕ) :
    Nat.card (Q0 (⊥ : SimpleGraph (Fin n))) = 6 ^ n := by
  rw [card_Q0_factor]
  have e : {τ : Fin n → SiteClass // AdmissibleClass (⊥ : SimpleGraph (Fin n)) τ} ≃
      (Fin n → SiteClass) :=
    Equiv.subtypeUnivEquiv (fun _ _ _ h => False.elim h)
  rw [Nat.card_congr e, Nat.card_fun, Nat.card_eq_fintype_card, Nat.card_eq_fintype_card,
      Fintype.card_fin]
  have hsc : Fintype.card SiteClass = 3 := by decide
  rw [hsc, ← mul_pow]
  norm_num

private lemma kappa_top_empty (n : ℕ) :
    kappa (⊤ : SimpleGraph (Fin n)) ∅ = 0 := by
  classical
  unfold kappa
  let H := (⊤ : SimpleGraph (Fin n)).induce ((∅ : Finset (Fin n)) : Set (Fin n))
  change Nat.card H.ConnectedComponent = 0
  have : IsEmpty H.ConnectedComponent :=
    ⟨SimpleGraph.ConnectedComponent.ind fun v => by rcases v with ⟨x, hx⟩; simp at hx⟩
  rw [Nat.card_eq_fintype_card, Fintype.card_eq_zero]

private lemma kappa_top_nonempty {n : ℕ} {U : Finset (Fin n)} (hU : U.Nonempty) :
    kappa (⊤ : SimpleGraph (Fin n)) U = 1 := by
  unfold kappa
  rcases hU with ⟨u0, hu0⟩
  let H := (⊤ : SimpleGraph (Fin n)).induce (U : Set (Fin n))
  change Nat.card H.ConnectedComponent = 1
  have : Unique H.ConnectedComponent :=
    { default := H.connectedComponentMk ⟨u0, hu0⟩
      uniq := SimpleGraph.ConnectedComponent.ind fun v => by
        refine SimpleGraph.ConnectedComponent.eq.mpr ?_
        by_cases hv : v.1 = u0
        · have heq : v = ⟨u0, hu0⟩ := Subtype.ext hv
          rw [heq]
        · exact SimpleGraph.Adj.reachable (G := H) hv }
  exact Nat.card_unique

/-- Proposition 3.5 (complete graph): `|𝒬_0(K_n)| = 2 * 4^n - 2^n`. -/
theorem card_Q0_top (n : ℕ) :
    Nat.card (Q0 (⊤ : SimpleGraph (Fin n))) = 2 * 4 ^ n - 2 ^ n := by
  rw [card_Q0_eq, ← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ (∅ : Finset (Fin n)))]
  rw [kappa_top_empty]
  have hsum :
      ∑ U ∈ Finset.univ.erase (∅ : Finset (Fin n)), 2 ^ kappa (⊤ : SimpleGraph (Fin n)) U =
        (2 ^ n - 1) * 2 := by
    calc
      ∑ U ∈ Finset.univ.erase (∅ : Finset (Fin n)), 2 ^ kappa (⊤ : SimpleGraph (Fin n)) U
          = ∑ _U ∈ Finset.univ.erase (∅ : Finset (Fin n)), 2 := by
            refine Finset.sum_congr rfl fun U hU => ?_
            have hne : U.Nonempty := Finset.nonempty_iff_ne_empty.mpr (Finset.ne_of_mem_erase hU)
            rw [kappa_top_nonempty hne]; rfl
      _ = (Finset.univ.erase (∅ : Finset (Fin n))).card * 2 := by
            rw [Finset.sum_const, smul_eq_mul]
      _ = (2 ^ n - 1) * 2 := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ,
                Fintype.card_finset, Fintype.card_fin]
  rw [hsum]
  have h1 : 1 ≤ 2 ^ n := Nat.one_le_two_pow
  have h2 : 2 ^ n ≤ 2 * 4 ^ n := by
    have h24 : 2 ^ n ≤ 4 ^ n := Nat.pow_le_pow_left (by omega) n
    omega
  zify [h1, h2]
  have h4 : (4 : ℤ) ^ n = (2 : ℤ) ^ n * (2 : ℤ) ^ n := by
    rw [← mul_pow]; norm_num
  rw [h4]
  ring

/-- Proposition 3.5 (universal bounds): `2 * 4^n - 2^n ≤ |𝒬_0(G)| ≤ 6^n`. -/
theorem card_Q0_bounds {n : ℕ} (G : SimpleGraph (Fin n)) :
    2 * 4 ^ n - 2 ^ n ≤ Nat.card (Q0 G) ∧ Nat.card (Q0 G) ≤ 6 ^ n :=
  ⟨card_Q0_top n ▸ card_Q0_antitone le_top, card_Q0_bot n ▸ card_Q0_antitone bot_le⟩

end IQPScaleExpansion
