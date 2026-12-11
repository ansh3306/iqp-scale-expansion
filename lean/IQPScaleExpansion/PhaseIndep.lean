/-
Copyright (c) 2026 Ansh Droch. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Ansh Droch
-/
module

public import Mathlib.Algebra.MvPolynomial.CommRing
public import Mathlib.Algebra.MvPolynomial.Equiv
public import Mathlib.Algebra.Polynomial.Roots
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Polynomial
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Tactic

/-!
# Linear Independence of Polynomial-Phase Exponentials (Lemma A.1)

Formalizes `lem:indep`:
1. Univariate case (`poly_exp_indep_one_var`): if `P_1, ..., P_m ∈ ℝ[X]` are pairwise distinct
   with `P_k(0) = 0` and `p_1, ..., p_m ∈ ℂ[X]` satisfy `∑_k p_k(t) e^{i P_k(t)} = 0` for all
   `t ∈ ℝ`, then `p_k = 0` for all `k`.
2. Multivariate case (`mvPoly_exp_indep`): if `P_1, ..., P_m ∈ ℝ[X_1, ..., X_n]` are pairwise
   distinct with zero constant term and `p_1, ..., p_m ∈ ℂ[X_1, ..., X_n]` satisfy
   `∑_k p_k(x) e^{i P_k(x)} = 0` for all `x ∈ ℝ^n`, then `p_k = 0` for all `k`.
3. Special case (`mvPoly_exp_linearIndependent`): `{x ↦ e^{i P_k(x)}}_{k=1}^m` is linearly
   independent over `ℂ`.
-/

public section

namespace IQPScaleExpansion

/-- Differential operator `D_Q q = q' + i q Q'` associated with a real phase polynomial `Q`. -/
noncomputable def phaseDiffOp (Q : Polynomial ℝ) (q : Polynomial ℂ) : Polynomial ℂ :=
  Polynomial.derivative q +
    Polynomial.C Complex.I * q * (Polynomial.derivative Q).map (algebraMap ℝ ℂ)

private lemma derivative_ne_zero_of_eval_zero {Q : Polynomial ℝ}
    (hQ : Q ≠ 0) (h0 : Polynomial.eval 0 Q = 0) :
    Polynomial.derivative Q ≠ 0 := by
  intro hderiv
  have hdeg : Q.natDegree = 0 := Polynomial.derivative_eq_zero.mp hderiv
  have hC : Q = Polynomial.C (Q.coeff 0) := Polynomial.eq_C_of_natDegree_eq_zero hdeg
  have hc0 : Q.coeff 0 = 0 := by
    have he := congrArg (Polynomial.eval 0) hC
    simp only [Polynomial.eval_C] at he
    linarith
  rw [hC, hc0, Polynomial.C_0] at hQ
  exact hQ rfl

private lemma eval_map_ofReal (R : Polynomial ℝ) (t : ℝ) :
    Polynomial.eval (Complex.ofReal t) (R.map (algebraMap ℝ ℂ)) =
      Complex.ofReal (Polynomial.eval t R) := by
  induction R using Polynomial.induction_on' with
  | add p q ihp ihq => simp [ihp, ihq]
  | monomial n a => simp

private lemma phaseDiffOp_ne_zero {Q : Polynomial ℝ} (hdQ : Polynomial.derivative Q ≠ 0)
    {q : Polynomial ℂ} (hq : q ≠ 0) :
    phaseDiffOp Q q ≠ 0 := by
  unfold phaseDiffOp
  set dQC : Polynomial ℂ := (Polynomial.derivative Q).map (algebraMap ℝ ℂ)
  have hdQC : dQC ≠ 0 := by
    intro h
    apply hdQ
    ext k
    have hk := congrArg (fun p : Polynomial ℂ => p.coeff k) h
    simp only [dQC, Polynomial.coeff_map, Polynomial.coeff_zero] at hk
    exact Complex.ofReal_eq_zero.mp hk
  have hprod : Polynomial.C Complex.I * q * dQC ≠ 0 :=
    mul_ne_zero (mul_ne_zero (Polynomial.C_ne_zero.mpr Complex.I_ne_zero) hq) hdQC
  by_cases hder : Polynomial.derivative q = 0
  · rw [hder, zero_add]
    exact hprod
  · have hdeg1 : (Polynomial.derivative q).natDegree < q.natDegree :=
      Polynomial.natDegree_derivative_lt (fun h0 =>
        hder (by rw [Polynomial.eq_C_of_natDegree_eq_zero h0, Polynomial.derivative_C]))
    have hdeg2 : q.natDegree ≤ (Polynomial.C Complex.I * q * dQC).natDegree := by
      rw [Polynomial.natDegree_mul
            (mul_ne_zero (Polynomial.C_ne_zero.mpr Complex.I_ne_zero) hq) hdQC,
          Polynomial.natDegree_C_mul Complex.I_ne_zero]
      omega
    have hlt :
        (Polynomial.derivative q).natDegree < (Polynomial.C Complex.I * q * dQC).natDegree :=
      lt_of_lt_of_le hdeg1 hdeg2
    intro hsum
    have hdeg_eq := Polynomial.natDegree_add_eq_right_of_natDegree_lt hlt
    rw [hsum, Polynomial.natDegree_zero] at hdeg_eq
    omega

private lemma phaseDiffOp_iter_ne_zero {Q : Polynomial ℝ} (hdQ : Polynomial.derivative Q ≠ 0)
    (r : ℕ) {q : Polynomial ℂ} (hq : q ≠ 0) :
    (phaseDiffOp Q)^[r] q ≠ 0 := by
  induction r generalizing q with
  | zero => exact hq
  | succ r ih =>
    rw [Function.iterate_succ_apply]
    exact ih (phaseDiffOp_ne_zero hdQ hq)

private lemma iterate_derivative_eq_zero_of_natDegree_lt (r : ℕ) {p : Polynomial ℂ}
    (h : p.natDegree < r) :
    (Polynomial.derivative)^[r] p = 0 := by
  induction r generalizing p with
  | zero => omega
  | succ r ih =>
    rw [Function.iterate_succ_apply]
    by_cases h0 : p.natDegree = 0
    · rw [Polynomial.eq_C_of_natDegree_eq_zero h0, Polynomial.derivative_C]
      exact Function.iterate_fixed Polynomial.derivative_zero r
    · exact ih (Nat.lt_of_lt_of_le (Polynomial.natDegree_derivative_lt h0) (Nat.lt_succ_iff.mp h))

private lemma hasDerivAt_poly_cexp (Q : Polynomial ℝ) (q : Polynomial ℂ) (t : ℝ) :
    HasDerivAt
      (fun s : ℝ => Polynomial.eval (Complex.ofReal s) q *
        Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval s Q)))
      (Polynomial.eval (Complex.ofReal t) (phaseDiffOp Q q) *
        Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t Q))) t := by
  have hq : HasDerivAt (fun s : ℝ => Polynomial.eval (Complex.ofReal s) q)
      (Polynomial.eval (Complex.ofReal t) (Polynomial.derivative q)) t :=
    (q.hasDerivAt (Complex.ofReal t)).comp_ofReal
  have hQ : HasDerivAt (fun s : ℝ => Complex.ofReal (Polynomial.eval s Q))
      (Complex.ofReal (Polynomial.eval t (Polynomial.derivative Q))) t :=
    (Q.hasDerivAt t).ofReal_comp
  have hIQ : HasDerivAt (fun s : ℝ => Complex.I * Complex.ofReal (Polynomial.eval s Q))
      (Complex.I * Complex.ofReal (Polynomial.eval t (Polynomial.derivative Q))) t :=
    hQ.const_mul Complex.I
  have hexp : HasDerivAt
      (fun s : ℝ => Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval s Q)))
      (Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t Q)) *
        (Complex.I * Complex.ofReal (Polynomial.eval t (Polynomial.derivative Q)))) t :=
    hIQ.cexp
  convert hq.mul hexp using 1
  unfold phaseDiffOp
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, eval_map_ofReal]
  ring

private lemma iter_deriv_poly_sum {m : ℕ} (p0 : Polynomial ℂ)
    (Q : Fin m → Polynomial ℝ) (p : Fin m → Polynomial ℂ) (r : ℕ)
    (h : ∀ t : ℝ,
      Polynomial.eval (Complex.ofReal t) p0 +
        ∑ j : Fin m, Polynomial.eval (Complex.ofReal t) (p j) *
          Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (Q j))) = 0) :
    ∀ t : ℝ,
      Polynomial.eval (Complex.ofReal t) ((Polynomial.derivative)^[r] p0) +
        ∑ j : Fin m, Polynomial.eval (Complex.ofReal t) ((phaseDiffOp (Q j))^[r] (p j)) *
          Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (Q j))) = 0 := by
  induction r generalizing p0 p with
  | zero => exact h
  | succ r ih =>
    intro t
    have hfun : (fun s : ℝ => Polynomial.eval (Complex.ofReal s) p0 +
        ∑ j : Fin m, Polynomial.eval (Complex.ofReal s) (p j) *
          Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval s (Q j)))) =
        fun _ => (0 : ℂ) :=
      funext h
    have h1 : ∀ s : ℝ,
        Polynomial.eval (Complex.ofReal s) (Polynomial.derivative p0) +
          ∑ j : Fin m, Polynomial.eval (Complex.ofReal s) (phaseDiffOp (Q j) (p j)) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval s (Q j))) = 0 := by
      intro s
      have hp0s : HasDerivAt (fun u : ℝ => Polynomial.eval (Complex.ofReal u) p0)
          (Polynomial.eval (Complex.ofReal s) (Polynomial.derivative p0)) s :=
        (p0.hasDerivAt (Complex.ofReal s)).comp_ofReal
      have hsums : HasDerivAt
          (fun u : ℝ => ∑ j : Fin m, Polynomial.eval (Complex.ofReal u) (p j) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval u (Q j))))
          (∑ j : Fin m, Polynomial.eval (Complex.ofReal s) (phaseDiffOp (Q j) (p j)) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval s (Q j)))) s := by
        convert HasDerivAt.sum fun j _ => hasDerivAt_poly_cexp (Q j) (p j) s using 1
        ext u
        simp
      have hd := (hp0s.add hsums).deriv
      change deriv (fun u : ℝ => Polynomial.eval (Complex.ofReal u) p0 +
        ∑ j : Fin m, Polynomial.eval (Complex.ofReal u) (p j) *
          Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval u (Q j)))) s = _ at hd
      rw [hfun, deriv_const] at hd
      exact hd.symm
    simpa only [Function.iterate_succ_apply] using
      ih (Polynomial.derivative p0) (fun j => phaseDiffOp (Q j) (p j)) h1 t

private lemma poly_complex_eq_zero_of_eval_real_zero {p : Polynomial ℂ}
    (h : ∀ t : ℝ, Polynomial.eval (Complex.ofReal t) p = 0) :
    p = 0 := by
  by_contra hp
  have hsub : Set.range Complex.ofReal ⊆ (p.roots.toFinset : Set ℂ) := by
    rintro _ ⟨t, rfl⟩
    simp only [Finset.mem_coe, Multiset.mem_toFinset, Polynomial.mem_roots hp,
      Polynomial.IsRoot.def]
    exact h t
  exact (Set.infinite_range_of_injective Complex.ofReal_injective)
    (p.roots.toFinset.finite_toSet.subset hsub)

private lemma poly_real_eq_zero_of_eval_zero {p : Polynomial ℝ}
    (h : ∀ t : ℝ, Polynomial.eval t p = 0) :
    p = 0 := by
  by_contra hp
  have hsub : (Set.univ : Set ℝ) ⊆ (p.roots.toFinset : Set ℝ) := by
    intro t _
    simp only [Finset.mem_coe, Multiset.mem_toFinset, Polynomial.mem_roots hp,
      Polynomial.IsRoot.def]
    exact h t
  exact Set.infinite_univ (p.roots.toFinset.finite_toSet.subset hsub)

/-- Lemma A.1 (univariate case): Exponentials of pairwise distinct real univariate polynomials
without constant term are linearly independent over `ℂ[X]`. -/
theorem poly_exp_indep_one_var :
    ∀ {m : ℕ} (P : Fin m → Polynomial ℝ) (p : Fin m → Polynomial ℂ),
      Function.Injective P →
      (∀ k, Polynomial.eval 0 (P k) = 0) →
      (∀ t : ℝ, ∑ k : Fin m, Polynomial.eval (Complex.ofReal t) (p k) *
        Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (P k))) = 0) →
      ∀ k, p k = 0
  | 0, _, _, _, _, _, k => Fin.elim0 k
  | m + 1, P, p, hP, h0, hsum, k => by
    let Q : Fin m → Polynomial ℝ := fun j => P j.succ - P 0
    have hQ_inj : Function.Injective Q := by
      intro i j hij
      have heq : P i.succ = P j.succ := sub_left_inj.mp hij
      exact Fin.succ_injective m (hP heq)
    have hQ_zero : ∀ j : Fin m, Polynomial.eval 0 (Q j) = 0 := by
      intro j
      simp [Q, h0]
    have hQ_ne : ∀ j : Fin m, Q j ≠ 0 := by
      intro j hQj
      have heq : P j.succ = P 0 := sub_eq_zero.mp hQj
      exact Fin.succ_ne_zero j (hP heq)
    have h_shifted : ∀ t : ℝ,
        Polynomial.eval (Complex.ofReal t) (p 0) +
          ∑ j : Fin m, Polynomial.eval (Complex.ofReal t) (p j.succ) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (Q j))) = 0 := by
      intro t
      have ht := congrArg
        (fun z : ℂ => z * Complex.exp (-(Complex.I * Complex.ofReal (Polynomial.eval t (P 0)))))
        (hsum t)
      rw [Fin.sum_univ_succ, add_mul, Finset.sum_mul, zero_mul] at ht
      have h0_term :
          Polynomial.eval (Complex.ofReal t) (p 0) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (P 0))) *
            Complex.exp (-(Complex.I * Complex.ofReal (Polynomial.eval t (P 0)))) =
          Polynomial.eval (Complex.ofReal t) (p 0) := by
        rw [mul_assoc, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero, mul_one]
      have hj_term : ∀ j : Fin m,
          Polynomial.eval (Complex.ofReal t) (p j.succ) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (P j.succ))) *
            Complex.exp (-(Complex.I * Complex.ofReal (Polynomial.eval t (P 0)))) =
          Polynomial.eval (Complex.ofReal t) (p j.succ) *
            Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (Q j))) := by
        intro j
        rw [mul_assoc, ← Complex.exp_add]
        congr 2
        simp only [Q, Polynomial.eval_sub, Complex.ofReal_sub]
        ring
      rw [h0_term] at ht
      simp_rw [hj_term] at ht
      exact ht
    have hp0 : p 0 = 0 := by
      by_contra hp0_ne
      set r := (p 0).natDegree + 1
      have hiter := iter_deriv_poly_sum (p 0) Q (fun j => p j.succ) r h_shifted
      have hder0 : (Polynomial.derivative)^[r] (p 0) = 0 :=
        iterate_derivative_eq_zero_of_natDegree_lt r (Nat.lt_succ_self _)
      simp only [hder0, Polynomial.eval_zero, zero_add] at hiter
      have hsucc_iter : ∀ j : Fin m, (phaseDiffOp (Q j))^[r] (p j.succ) = 0 :=
        poly_exp_indep_one_var Q (fun j => (phaseDiffOp (Q j))^[r] (p j.succ))
          hQ_inj hQ_zero hiter
      have hsucc0 : ∀ j : Fin m, p j.succ = 0 := by
        intro j
        by_contra hpj
        exact phaseDiffOp_iter_ne_zero
          (derivative_ne_zero_of_eval_zero (hQ_ne j) (hQ_zero j)) r hpj (hsucc_iter j)
      have hp0_eval : ∀ t : ℝ, Polynomial.eval (Complex.ofReal t) (p 0) = 0 := by
        intro t
        have ht := h_shifted t
        simp only [hsucc0, Polynomial.eval_zero, zero_mul, Finset.sum_const_zero, add_zero] at ht
        exact ht
      exact hp0_ne (poly_complex_eq_zero_of_eval_real_zero hp0_eval)
    have hsucc_sum : ∀ t : ℝ,
        ∑ j : Fin m, Polynomial.eval (Complex.ofReal t) (p j.succ) *
          Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (Q j))) = 0 := by
      intro t
      have ht := h_shifted t
      simp only [hp0, Polynomial.eval_zero, zero_add] at ht
      exact ht
    have hsucc : ∀ j : Fin m, p j.succ = 0 :=
      poly_exp_indep_one_var Q (fun j => p j.succ) hQ_inj hQ_zero hsucc_sum
    refine Fin.cases hp0 hsucc k

private lemma eval_finSuccEquiv {R : Type*} [CommRing R] {n : ℕ}
    (P : MvPolynomial (Fin (n + 1)) R) (a : R) (b : Fin n → R) :
    MvPolynomial.eval (Fin.cons a b) P =
      Polynomial.eval a ((MvPolynomial.finSuccEquiv R n P).map (MvPolynomial.eval b)) := by
  induction P using MvPolynomial.induction_on with
  | C c =>
    have hc : MvPolynomial.finSuccEquiv R n (MvPolynomial.C c) = Polynomial.C (MvPolynomial.C c) :=
      AlgEquiv.commutes (MvPolynomial.finSuccEquiv R n) c
    simp [hc]
  | add p q ihp ihq => simp [ihp, ihq]
  | mul_X p i ihp =>
    simp only [map_mul, Polynomial.map_mul, Polynomial.eval_mul, ihp]
    congr 1
    cases i using Fin.cases with
    | zero => simp [MvPolynomial.finSuccEquiv_X_zero]
    | succ j => simp [MvPolynomial.finSuccEquiv_X_succ]

private lemma mvPoly_complex_exists_eval_real_ne_zero :
    ∀ {n : ℕ} (P : MvPolynomial (Fin n) ℂ),
      P ≠ 0 → ∃ x : Fin n → ℝ, MvPolynomial.eval (fun j => Complex.ofReal (x j)) P ≠ 0
  | 0, P, hP => by
    refine ⟨Fin.elim0, ?_⟩
    have hC : P = MvPolynomial.C (MvPolynomial.constantCoeff P) :=
      MvPolynomial.eq_C_of_isEmpty P
    have hc : MvPolynomial.constantCoeff P ≠ 0 := by
      intro hc0
      apply hP
      rw [hC, hc0, MvPolynomial.C_0]
    rw [hC, MvPolynomial.eval_C]
    exact hc
  | n + 1, P, hP => by
    let e := MvPolynomial.finSuccEquiv ℂ n
    have heP : e P ≠ 0 := fun h => hP (e.injective (by rw [h, map_zero]))
    set d := (e P).natDegree
    have hcoeff : (e P).coeff d ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr heP
    rcases mvPoly_complex_exists_eval_real_ne_zero ((e P).coeff d) hcoeff with ⟨y, hy⟩
    let r : Polynomial ℂ := (e P).map (MvPolynomial.eval (fun j => Complex.ofReal (y j)))
    have hr : r ≠ 0 := by
      intro hr0
      apply hy
      have hc := congrArg (fun q : Polynomial ℂ => q.coeff d) hr0
      simpa [r] using hc
    have hex_t : ∃ t : ℝ, Polynomial.eval (Complex.ofReal t) r ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hr (poly_complex_eq_zero_of_eval_real_zero hall)
    rcases hex_t with ⟨t, ht⟩
    let x : Fin (n + 1) → ℝ := Fin.cons t y
    refine ⟨x, ?_⟩
    have hcons : (fun j : Fin (n + 1) => Complex.ofReal (x j)) =
        Fin.cons (Complex.ofReal t) (fun j : Fin n => Complex.ofReal (y j)) := by
      funext j
      cases j using Fin.cases with
      | zero => rfl
      | succ i => rfl
    rw [hcons, eval_finSuccEquiv]
    exact ht

private lemma mvPoly_real_exists_eval_ne_zero :
    ∀ {n : ℕ} (P : MvPolynomial (Fin n) ℝ),
      P ≠ 0 → ∃ x : Fin n → ℝ, MvPolynomial.eval x P ≠ 0
  | 0, P, hP => by
    refine ⟨Fin.elim0, ?_⟩
    have hC : P = MvPolynomial.C (MvPolynomial.constantCoeff P) :=
      MvPolynomial.eq_C_of_isEmpty P
    have hc : MvPolynomial.constantCoeff P ≠ 0 := by
      intro hc0
      apply hP
      rw [hC, hc0, MvPolynomial.C_0]
    rw [hC, MvPolynomial.eval_C]
    exact hc
  | n + 1, P, hP => by
    let e := MvPolynomial.finSuccEquiv ℝ n
    have heP : e P ≠ 0 := fun h => hP (e.injective (by rw [h, map_zero]))
    set d := (e P).natDegree
    have hcoeff : (e P).coeff d ≠ 0 := Polynomial.leadingCoeff_ne_zero.mpr heP
    rcases mvPoly_real_exists_eval_ne_zero ((e P).coeff d) hcoeff with ⟨y, hy⟩
    let r : Polynomial ℝ := (e P).map (MvPolynomial.eval y)
    have hr : r ≠ 0 := by
      intro hr0
      apply hy
      have hc := congrArg (fun q : Polynomial ℝ => q.coeff d) hr0
      simpa [r] using hc
    have hex_t : ∃ t : ℝ, Polynomial.eval t r ≠ 0 := by
      by_contra hall
      push Not at hall
      exact hr (poly_real_eq_zero_of_eval_zero hall)
    rcases hex_t with ⟨t, ht⟩
    refine ⟨Fin.cons t y, ?_⟩
    rw [eval_finSuccEquiv]
    exact ht

private lemma eval_mvPoly_map_ofReal {n : ℕ} (P : MvPolynomial (Fin n) ℝ) (v : Fin n → ℝ) :
    MvPolynomial.eval (fun j => Complex.ofReal (v j)) (MvPolynomial.map (algebraMap ℝ ℂ) P) =
      Complex.ofReal (MvPolynomial.eval v P) := by
  induction P using MvPolynomial.induction_on with
  | C c => simp
  | add p q ihp ihq => simp [ihp, ihq]
  | mul_X p i ihp => simp [ihp]

/-- Restriction of a real multivariate polynomial along the ray `t ↦ t • v`. -/
noncomputable def rayPolyReal {n : ℕ} (v : Fin n → ℝ) (P : MvPolynomial (Fin n) ℝ) :
    Polynomial ℝ :=
  MvPolynomial.eval₂ Polynomial.C (fun j => Polynomial.C (v j) * Polynomial.X) P

/-- Restriction of a complex multivariate polynomial along the ray `t ↦ t • v`. -/
noncomputable def rayPolyComplex {n : ℕ} (v : Fin n → ℝ) (p : MvPolynomial (Fin n) ℂ) :
    Polynomial ℂ :=
  MvPolynomial.eval₂ Polynomial.C (fun j => Polynomial.C (Complex.ofReal (v j)) * Polynomial.X) p

private lemma eval_rayPolyReal {n : ℕ} (v : Fin n → ℝ) (P : MvPolynomial (Fin n) ℝ) (t : ℝ) :
    Polynomial.eval t (rayPolyReal v P) = MvPolynomial.eval (fun j => t * v j) P := by
  unfold rayPolyReal
  induction P using MvPolynomial.induction_on with
  | C c => simp
  | add p q ihp ihq => simp [ihp, ihq]
  | mul_X p j ihp =>
    simp only [MvPolynomial.eval₂_mul, MvPolynomial.eval₂_X, map_mul, Polynomial.eval_mul,
      Polynomial.eval_C, Polynomial.eval_X, MvPolynomial.eval_X, ihp]
    ring

private lemma eval_rayPolyComplex {n : ℕ} (v : Fin n → ℝ) (p : MvPolynomial (Fin n) ℂ) (t : ℝ) :
    Polynomial.eval (Complex.ofReal t) (rayPolyComplex v p) =
      MvPolynomial.eval (fun j => Complex.ofReal (t * v j)) p := by
  unfold rayPolyComplex
  induction p using MvPolynomial.induction_on with
  | C c => simp
  | add a b iha ihb => simp [iha, ihb]
  | mul_X a j iha =>
    simp only [MvPolynomial.eval₂_mul, MvPolynomial.eval₂_X, map_mul, Polynomial.eval_mul,
      Polynomial.eval_C, Polynomial.eval_X, MvPolynomial.eval_X, Complex.ofReal_mul, iha]
    ring

/-- Lemma A.1 (multivariate case): If `P_1, ..., P_m ∈ ℝ[X_1, ..., X_n]` are pairwise distinct
with zero constant term and `p_1, ..., p_m ∈ ℂ[X_1, ..., X_n]` satisfy
`∑_k p_k(x) e^{i P_k(x)} = 0` for all `x ∈ ℝ^n`, then `p_k = 0` for all `k`. -/
theorem mvPoly_exp_indep {n m : ℕ}
    (P : Fin m → MvPolynomial (Fin n) ℝ) (p : Fin m → MvPolynomial (Fin n) ℂ)
    (hP : Function.Injective P)
    (h0 : ∀ k, MvPolynomial.constantCoeff (P k) = 0)
    (hsum : ∀ x : Fin n → ℝ,
      ∑ k : Fin m, MvPolynomial.eval (fun j => Complex.ofReal (x j)) (p k) *
        Complex.exp (Complex.I * Complex.ofReal (MvPolynomial.eval x (P k))) = 0) :
    ∀ k, p k = 0 := by
  intro k
  by_contra hpk
  let diffProd : MvPolynomial (Fin n) ℝ :=
    ∏ a : Fin m, ∏ b ∈ Finset.univ.filter (fun b : Fin m => a < b), (P a - P b)
  have hdiff_ne : diffProd ≠ 0 := by
    refine Finset.prod_ne_zero_iff.mpr fun a _ => Finset.prod_ne_zero_iff.mpr fun b hb => ?_
    have hab : a < b := (Finset.mem_filter.mp hb).2
    intro hsub
    exact ne_of_lt hab (hP (sub_eq_zero.mp hsub))
  rcases mvPoly_real_exists_eval_ne_zero diffProd hdiff_ne with ⟨v0, hv0⟩
  let diffProdC : MvPolynomial (Fin n) ℂ := MvPolynomial.map (algebraMap ℝ ℂ) diffProd
  have hdiffC_ne : diffProdC ≠ 0 := by
    intro h0C
    have hev := congrArg (MvPolynomial.eval (fun j => Complex.ofReal (v0 j))) h0C
    rw [eval_mvPoly_map_ofReal, map_zero, Complex.ofReal_eq_zero] at hev
    exact hv0 hev
  have hprod_ne : p k * diffProdC ≠ 0 := mul_ne_zero hpk hdiffC_ne
  rcases mvPoly_complex_exists_eval_real_ne_zero (p k * diffProdC) hprod_ne with ⟨v, hv⟩
  rw [map_mul, mul_ne_zero_iff] at hv
  have hv_pk : MvPolynomial.eval (fun j => Complex.ofReal (v j)) (p k) ≠ 0 := hv.1
  have hv_diff : MvPolynomial.eval v diffProd ≠ 0 := by
    intro h0v
    apply hv.2
    rw [eval_mvPoly_map_ofReal, h0v, Complex.ofReal_zero]
  have hray_inj : Function.Injective (fun a : Fin m => rayPolyReal v (P a)) := by
    intro a b hab
    by_contra hne
    have hpair : MvPolynomial.eval v (P a - P b) = 0 := by
      have heval1 := congrArg (Polynomial.eval 1) hab
      rw [eval_rayPolyReal, eval_rayPolyReal] at heval1
      have hv1 : (fun j : Fin n => (1 : ℝ) * v j) = v := by funext j; ring
      rw [hv1] at heval1
      simp only [map_sub, sub_eq_zero]
      exact heval1
    apply hv_diff
    rcases lt_trichotomy a b with hlt | rfl | hgt
    · have ha_mem : a ∈ Finset.univ := Finset.mem_univ a
      have hb_mem : b ∈ Finset.univ.filter (fun b : Fin m => a < b) :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ b, hlt⟩
      simp only [diffProd, map_prod]
      exact Finset.prod_eq_zero ha_mem (Finset.prod_eq_zero hb_mem hpair)
    · exact False.elim (hne rfl)
    · have hb_mem : b ∈ Finset.univ := Finset.mem_univ b
      have ha_mem : a ∈ Finset.univ.filter (fun a : Fin m => b < a) :=
        Finset.mem_filter.mpr ⟨Finset.mem_univ a, hgt⟩
      have hpair' : MvPolynomial.eval v (P b - P a) = 0 := by
        simp only [map_sub] at hpair ⊢; linarith
      simp only [diffProd, map_prod]
      exact Finset.prod_eq_zero hb_mem (Finset.prod_eq_zero ha_mem hpair')
  have hray_zero : ∀ a : Fin m, Polynomial.eval 0 (rayPolyReal v (P a)) = 0 := by
    intro a
    rw [eval_rayPolyReal]
    have hz : (fun j : Fin n => (0 : ℝ) * v j) = 0 := by funext j; simp
    rw [hz, MvPolynomial.eval_zero, h0 a]
  have hray_sum : ∀ t : ℝ,
      ∑ a : Fin m, Polynomial.eval (Complex.ofReal t) (rayPolyComplex v (p a)) *
        Complex.exp (Complex.I * Complex.ofReal (Polynomial.eval t (rayPolyReal v (P a)))) = 0 := by
    intro t
    simp_rw [eval_rayPolyComplex, eval_rayPolyReal]
    exact hsum (fun j => t * v j)
  have hray_pk0 := poly_exp_indep_one_var (fun a => rayPolyReal v (P a))
    (fun a => rayPolyComplex v (p a)) hray_inj hray_zero hray_sum k
  have heval1 := congrArg (Polynomial.eval (Complex.ofReal 1)) hray_pk0
  rw [eval_rayPolyComplex, Polynomial.eval_zero] at heval1
  have hv1 : (fun j : Fin n => Complex.ofReal ((1 : ℝ) * v j)) =
      fun j => Complex.ofReal (v j) := by
    funext j; simp
  rw [hv1] at heval1
  exact hv_pk heval1

/-- Lemma A.1 (corollary): Complex exponential functions `{x ↦ e^{i P_k(x)}}` for pairwise distinct
real polynomials `P_k` without constant term are linearly independent over `ℂ`. -/
theorem mvPoly_exp_linearIndependent {n m : ℕ}
    (P : Fin m → MvPolynomial (Fin n) ℝ)
    (hP : Function.Injective P)
    (h0 : ∀ k, MvPolynomial.constantCoeff (P k) = 0) :
    LinearIndependent ℂ (fun (k : Fin m) (x : Fin n → ℝ) =>
      Complex.exp (Complex.I * Complex.ofReal (MvPolynomial.eval x (P k)))) := by
  rw [Fintype.linearIndependent_iff]
  intro c hc k
  have hres := mvPoly_exp_indep P (fun a => MvPolynomial.C (c a)) hP h0
    (fun x => by
      have hcx := congrFun hc x
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hcx
      simpa only [MvPolynomial.eval_C] using hcx) k
  have hcoeff := congrArg MvPolynomial.constantCoeff hres
  simpa using hcoeff

end IQPScaleExpansion
