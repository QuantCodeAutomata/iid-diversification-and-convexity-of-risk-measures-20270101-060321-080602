# IID diversification and convexity of risk measures

Qinghua Ren and Ruodu Wang (2027), [arXiv:2612.50212v1](https://arxiv.org/abs/2612.50212).

The paper is theoretical and reports no numerical values apart from those of its examples.
The checks here are finite numerical tests on synthetic losses: they can exhibit a
counterexample, but a property "holds" only in the sense that no violation was found.
82 of 82 statements in the tables below are reproduced.

Common setup (`src/config.py`): 200,000 draws per iid copy (1,000,000 in the sampled
pooling checks of Example 5.2, 2,000,000 in the Theorem 4.2 construction), seeds 11, 23
and 37, the same draws on both sides of each inequality, and a Monte Carlo violation
recorded when the difference exceeds 4 standard errors (20 batches) plus 1e-9.
Finite-support laws are evaluated exactly. Test losses are two-point, Bernoulli, uniform, truncated normal and a
mixture; weight pairs u ≺ v come from Dirichlet draws and Robin-Hood transfers or
permutation averages.

## Table 1: characterization of functional convexity

"Yes" in the paper means that the property is equivalent to convexity of the functional.

| Functional | IDM | IDC, IPM, IPC | Numerical evidence | Verdict |
|---|---|---|---|---|
| Expected loss | Yes | Yes | Convex losses pass all four; each non-convex loss tested fails IPC | reproduced |
| Shortfall risk measure | Yes | No | Convex losses pass IDM; the Example 3.4 loss passes IDC, IPM, IPC and fails IDM | reproduced |
| OCE with separated contact | Yes | No | Convex losses pass IDM; the Example 3.7 OCE passes IDC, IPM, IPC and fails IDM | reproduced |
| Continuous distortion risk measure | Yes | No | Concave distortions pass IDM; h(p) = p² fails it | partially reproduced (IDM only) |

## Table 2: counterexamples separating the properties

| Example | Paper (IDM / IDC / IPM / IPC) | Observed | Verdict |
|---|---|---|---|
| 3.4 and 3.7 | No / Yes / Yes / Yes | IDM violated; no violation of IDC, IPM, IPC | reproduced |
| 5.1 | No / Yes / No / Yes | IDM and IPM violated; no violation of IDC, IPC | reproduced |
| 5.2 | No / No / Yes / Yes | IDM and IDC violated; pools leave ρ unchanged | reproduced |

Table 2 also marks CX and CC as failing for all three. This follows from the observed IDM
failures through Proposition 2.2 and is not tested separately.

## Monte Carlo verification of the implication hierarchy among convexity, quasiconvexity, convex-order consistency, and the four iid diversification properties (Proposition 2.2)

Tests the majorization order, the convex-order comparison of X^u and X^v for φ(x) = x², |x|
and e^x, and implications (i)–(viii) on functionals known to be convex (expected loss,
shortfall, distortion).

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| majorization order and weight vectors behind (v)-(viii) | Section 2.1 | 170 cases, all as expected: True | reproduced |
| u < v implies E[phi(X^u)] <= E[phi(X^v)] for convex phi | X^u <=_cx X^v | 0 violations in 2592 checks | reproduced |
| test functionals are CX | premise of (i) | 0 violations in 480 checks | reproduced |
| (i) CX => QC | holds | 0 violations in 480 checks | reproduced |
| (ii) QC + LSC => CC (mean-preserving spreads) | holds | 0 violations in 32 checks | reproduced |
| (iii), (iv) QC or CC => IDM | holds | 0 violations in 3456 checks | reproduced |
| (v) IDM => IPM | holds | 0 violations in 540 checks | reproduced |
| (vi) IDM => IDC | holds | 0 violations in 2160 checks | reproduced |
| (vii), (viii) IPM or IDC => IPC | holds | 0 violations in 432 checks | reproduced |

The check of (ii) covers mean-preserving spreads only. Tables: `exp1_*.csv`; figure:
`exp1_convex_order_and_pooling.png`.

## Expected-loss functionals: numerical verification that the weakest iid diversification requirement (IPC) characterizes convexity of the generator (Proposition 3.1)

Tests the four properties for convex losses and searches a 201 × 201 grid of two-point
risks on [-5, 5]² for IPC violations, using the exact identity from the proof.

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| convex l: E_l satisfies IDM | holds | 0 violations in 2592 checks | reproduced |
| convex l: E_l satisfies IDC | holds | 0 violations in 1620 checks | reproduced |
| convex l: E_l satisfies IPM | holds | 0 violations in 405 checks | reproduced |
| convex l: E_l satisfies IPC | holds | 0 violations in 324 checks | reproduced |
| convex l = x^2: IPC | holds | 0 violating pairs, max Delta 0 | reproduced |
| convex l = exp(x): IPC | holds | 0 violating pairs, max Delta 0 | reproduced |
| convex l = max(0,x): IPC | holds | 0 violating pairs, max Delta 0 | reproduced |
| non-convex l = sin(x): IPC | fails for some two-point X | 10000 violating pairs, max Delta 0.9999 | reproduced |
| non-convex l = x^4-2x^2: IPC | fails for some two-point X | 1018 violating pairs, max Delta 0.5 | reproduced |
| non-convex l = example_3.4: IPC | fails for some two-point X | 1734 violating pairs, max Delta 0.005366 | reproduced |
| non-convex l = example_3.6: IPC | fails for some two-point X | 4945 violating pairs, max Delta 0.1075 | reproduced |
| E_l(X^[2]) - E_l(X) = [l((x+y)/2) - (l(x)+l(y))/2] / 2 | identity (proof of Proposition 3.1) | max relative error 1.72e-16 | reproduced |

Tables: `exp2_*.csv`; figure: `exp2_midpoint_gap.png`.

## Shortfall risk measures: numerical verification that IDM is equivalent to convexity of the loss function (Theorem 3.2), the cross-zero midpoint-convexity necessary condition (Proposition 3.3), and the IDC/IPM-but-not-IDM counterexample (Example 3.4)

The shortfall value is found by root bracketing. IDM failure of the Example 3.4 measure is
sought with the two-point construction in the proof of Theorem 3.2 and with random laws
with atoms in [-10, 5].

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| solver: rho(X) = log E[e^X] for l = e^x - 1 | identity | max absolute error 3.72e-14 | reproduced |
| convex l: IDM holds (Theorem 3.2) | holds | 0 violations in 1728 checks | reproduced |
| convex l: IDC, IPM, IPC hold (Proposition 2.2) | hold | 0 violations over all four properties | reproduced |
| Example 3.4: l(0) = 0 and l' > 0 | holds | l(0) = 0, min l' = 0.4375 | reproduced |
| Example 3.4: l'' < 0 exactly for x < -log 16 | holds | max l'' left -1.38e-04, min l'' right 8.11e-05 | reproduced |
| Example 3.4: cross-zero identity and midpoint convexity | holds | max relative error 2.94e-15 | reproduced |
| Example 3.4: IDC holds | holds | 0 violations in 3675 checks | reproduced |
| Example 3.4: IPM holds | holds | 0 violations in 3162 checks | reproduced |
| Example 3.4: IPC holds | holds | 0 violations in 135 checks | reproduced |
| Example 3.4: IDM fails (construction of Theorem 3.2) | fails | 48 of 72 instances, max rho(Y^u)-rho(Y^v) = 0.008596 | reproduced |
| Example 3.4: IDM fails (random search) | fails | 134 violations in 3000 random wide-range instances; 0 in 1080 checks on the common test laws | reproduced |
| IDM fails exactly where l(x-t)+l(x+t) < 2 l(x) | proof of Theorem 3.2 | sign agreement on 100.0% of instances | reproduced |
| Proposition 3.3: 2 l((x+y)/2) <= l(x) + l(y) for x < 0 < y | holds | 0 violations in 3600 pairs | reproduced |
| E[l(X)] = 0 and rho((X1+X2)/2) <= 0 for p = l(y)/(l(y)-l(x)) | holds | max relative \|E l(X)\| 2.0e-16, max rho pooled -0.00187 | reproduced |

The paper gives no explicit failing instance. The common test laws, with supports inside
[-3, 5], produce no IDM violation; the violations come from the construction and the
wider random laws. The largest random instance (`exp3_worst_random_instance.csv`) has
difference 0.0115. Tables: `exp3_*.csv`; figure: `exp3_example34.png`.

## Optimized certainty equivalents (OCE): numerical verification of the IDM⟺convexity characterization under the uniform gap condition (Theorem 3.5), the nonconvex-generator/nonconvex-OCE example (Example 3.7), and the role of the uniform gap condition (Example 3.6)

The OCE is minimized by a grid bracket followed by bounded refinement. For Example 3.6 the
infimum is not attained, so E[g₀(X - m)] is evaluated along m = -5, ..., -60. Random laws for the
IDM search of Example 3.7 have atoms in [-20, 5].

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| E[X] <= rho(X) <= E[l(X)] | holds | 36 of 36 cases within bounds | reproduced |
| convex l: (3.5) equals E[X] + inf E[g(X-m)] (3.6) | identity | max absolute difference 7.73e-10 | reproduced |
| Example 3.7: g >= 0 with equality only at 0 (uniform gap) | holds | min g = 0.00e+00 at x = 0.00e+00, min over \|x\|>=1 is 0.2613 | reproduced |
| Example 3.7: g = y^2 - y - log y with y = e^{x/2} | identity | max relative error 1.18e-15 | reproduced |
| Example 3.6: l_0 is C^2, increasing, l_0(0)=0, l_0(x)>=x | holds | slope jump 1.3e-10, curvature jump 2.0e-05, min increment 8.9e-16 | reproduced |
| Example 3.6: l_0 is not convex, l_0''(2) = -e^{-2} | l_0''(2) < 0 | l_0''(2) = -0.135335 | reproduced |
| convex l: IDM holds (Theorem 3.5) | holds | 0 violations in 1728 checks | reproduced |
| convex l: IDC, IPM, IPC hold (Proposition 2.2) | hold | 0 violations over all four properties | reproduced |
| Example 3.7: IDC holds | holds | 0 violations in 1675 checks | reproduced |
| Example 3.7: IPM holds | holds | 0 violations in 1162 checks | reproduced |
| Example 3.7: IPC holds | holds | 0 violations in 135 checks | reproduced |
| Example 3.7: IDM and convexity fail (construction of Theorem 3.5) | fail | 35 of 45 instances, max [rho(Y^u)-rho(Y^v)]/p = 0.212 | reproduced |
| Example 3.7: IDM fails (random search) | fails | 410 violations in 2000 random wide-range instances; 0 in 1080 checks on the common test laws | reproduced |
| rho(Y^w)/p -> l(w1 z) + l(w2 z), equation (3.8) | limit | max error 7.30e-03 at p = 1e-05 | reproduced |
| Example 3.6: rho(X) = E[X] | equality | max \|rho(X) - E[X]\| = 4.07e-23 | reproduced |
| Example 3.6: rho is convex although l_0 is not | convex | 0 convexity violations in 120; 0 IDM violations in 864 | reproduced |

As for Example 3.4, the common test laws produce no IDM violation for Example 3.7. The
largest random instance (`exp4_worst_random_instance.csv`) has difference 0.0577. The
error in the limit (3.8) falls roughly in proportion to p (`exp4_limit_38.csv`). Tables:
`exp4_*.csv`; figure: `exp4_oce.png`.

## Continuous distortion risk measures: numerical verification that IDM is equivalent to concavity of the distortion function (Theorem 4.2), and the failure of the characterization without continuity (Example 4.3)

Concave distortions are √p and CVaR at level 0.9; the non-concave one is p². Also checks
the construction in the proof of Theorem 4.2, the limit in Lemma 4.1 and Example 4.3.

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| rho_h: exact sum, CVaR formula and quadrature agree | identity | max error 0.0e+00 (CVaR formula), 1.7e-03 (samples vs quadrature) | reproduced |
| rho_h is normalised, monetary, positively homogeneous, law invariant | holds | max error 7.1e-15 | reproduced |
| concave h: IDM holds (Theorem 4.2) | holds | 0 violations in 1728 checks | reproduced |
| concave h: IDC, IPM, IPC hold (Proposition 2.2) | hold | 0 violations over all four properties | reproduced |
| h = p^2: IDM fails (Theorem 4.2) | fails | 891 of 891 Bernoulli instances (max 0.0563), 2963 of 3000 random instances, 812 of 864 checks on the common test laws | reproduced |
| proof of Theorem 4.2: u=(1-2e,e,e), v=(1-2e,2e,0) violates IDM for h = p^2 | limit 0.0200 | 0.0261 at eta=0.2, 0.0209 at eta=0.05, 0.0196 at eta=0.01 (e=1e-06) | reproduced |
| same construction, concave h: no violation | no violation | 0 of 30 violated | reproduced |
| Lemma 4.1: difference quotient tends to the integral (4.3) | limit | max relative error 2.2e-03 at e = 1e-08 | reproduced |
| Example 4.3: rho_h = ess inf X | equality | max \|rho(X^w) - ess inf X\| = 4.4e-16 | reproduced |
| Example 4.3: IDM holds with equality | equality | max \|rho(X^u) - rho(X^v)\| = 8.9e-16, 0 violations in 732 | reproduced |
| Example 4.3: convexity and quasi-convexity fail for Y = 1 - X | fail | rho(X) = 6.6e-07, rho(Y) = 3.0e-06, rho((X+Y)/2) = 0.500000 | reproduced |

- In the proof construction, the difference quotient for p² at ε = 1e-6 approaches the
  limit 0.02 as η decreases (`exp5_theorem42_construction.csv`).
- In Lemma 4.1, the error is about proportional to ε for p² and to √ε for √p
  (`exp5_lemma41.csv`).
- The sample minimum is a biased estimator of ess inf after pooling: with 200,000 draws
  the bias reaches 0.39 for the truncated normal with n = 5 (`exp5_essinf_bias.csv`).
  The IDM equality of Example 4.3 is therefore checked on exact finite supports.

Tables: `exp5_*.csv`; figure: `exp5_distortion.png`.

## Counterexample separating IDC from IPM: the distribution-based functional of Example 5.1 (IDC holds, IPM fails)

Uses exact rational arithmetic for the Bernoulli(1/2) pools, and random finite-support
laws inside and outside D₂ for IDC.

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| X^[2] belongs to D_2 and rho(X^[2]) = 1/2 | 1/2 | 1/2 | reproduced |
| X^[3] has the four atoms 0, 1/3, 2/3, 1, so it is not in D_2 | 0, 1/3, 2/3, 1 | 0 1/3 2/3 1; in D2: False | reproduced |
| rho(X^[3]) = 3/2 | 3/2 | 3/2 | reproduced |
| IPM fails | rho(X^[3]) > rho(X^[2]) | 3/2 > 1/2 | reproduced |
| IDM fails: (1/3,1/3,1/3) is majorised by (1/2,1/2,0) | fails | rho(X^u) = 3/2, rho(X^v) = 1/2 | reproduced |
| IPC holds for the Bernoulli pools (Table 2) | holds | rho(X^[n]) <= rho(X) = 3/2 | reproduced |
| IDC holds for X not in D_2 | holds | 0 violations in 4000 checks | reproduced |
| IDC holds with rho(X^w) = rho(X) = EX for X in D_2 | equality | max \|rho(X^w) - EX\| = 5.3e-15 over 4000 checks | reproduced |
| X^w = S_1 + S_2 with uncorrelated sums for uniform Z | iid sums | max error 6.7e-16, max \|corr\| 0.0025 | reproduced |
| normalised, law invariant, cash additive, positively homogeneous | holds | max error 4.4e-16 | reproduced |

For uniform summands, the two sums S₁ and S₂ are independent by construction; the
numerical check covers only their correlation. Tables: `exp6_*.csv`; figure:
`exp6_pools.png`.

## Counterexample separating IPM from IDC: the moment-based functional of Example 5.2 (IPM holds, IDC fails)

With X ~ Bernoulli(1/3), Y = X₁/3 + 2X₂/3 takes the values 0, 1/3, 2/3, 1 with
probabilities 4/9, 2/9, 2/9, 1/9, giving ρ(X) = 11/6 and ρ(Y) = 293/150.

| Statement | Paper | Observed | Verdict |
|---|---|---|---|
| Var(X) = 2/9 and E[(X-EX)^3] = 2/27 for Bernoulli(1/3) | 2/9, 2/27 | 2/9, 2/27 | reproduced |
| Var(Y) = (5/9) Var(X) and third moment of Y is 1/3 of that of X | 5/9, 1/3 | 5/9, 1/3 | reproduced |
| rho(Y) - rho(X) = 3/25 > 0 | 3/25 | 3/25 | reproduced |
| IDM fails: (1/2,1/2) is majorised by (1/3,2/3) and IPM keeps rho(X^[2]) = rho(X) | fails | rho(X^v) - rho(X^u) = 3/25 | reproduced |
| Var(X^[n]) = Var(X)/n and third moment = m3/n^2 (exact laws) | identity | max error 8.9e-16 | reproduced |
| rho(X^[n]) = rho(X) for n = 1..10 (exact laws) | equality | max \|difference\| 9.8e-15 | reproduced |
| rho(X^[n]) = rho(X) for n = 1..10 (Monte Carlo) | equality | 0 violations in 210 checks | reproduced |
| IDC fails for positively skewed finite laws | fails | 120 of 120 weights violate, max difference 0.6166 | reproduced |
| IDC fails on samples of the Bernoulli, two-point and Beta(1,4) losses | fails | bernoulli: 117/120, two_point: 118/120, beta_right: 118/120 | reproduced |
| normalised, law invariant, cash additive | holds | max error 1.2e-13 | reproduced |

Tables: `exp7_*.csv`; figure: `exp7_weights.png`.

## Deviations from the paper

- **Data.** The paper uses no data. All losses are synthetic
  (`data/generate_synthetic.py`); distributions, sample sizes, seeds, tolerances, grids
  and weight vectors are choices made here.
- **Probability space.** Bounded losses on an atomless space are represented by finite
  samples or finite-support laws.
- **CC and lower semicontinuity.** Convex-order consistency is tested through the pairs
  X^u ≤_cx X^v; lower semicontinuity cannot be tested numerically.
- **D₂ membership.** It is decided only by a convolution witness or by counting support
  points in the cases where that is conclusive; other laws raise an error.
- **Counterexample searches.** Random laws with wider supports than the common test laws
  were added to find the IDM failures of Examples 3.4 and 3.7.
- **Example 3.6.** The infimum is approximated along a finite sequence m → -∞.
- **Example 4.3.** IDM equality is checked on exact finite-support laws; sample minima are
  only used to measure the estimation bias.
- **Example 5.2.** The law of Y = X₁/3 + 2X₂/3 is computed by convolution and has four
  atoms, 0, 1/3, 2/3 and 1.

## Not reproduced

- The "No" entries of Table 1 for IDC, IPM and IPC of continuous distortion risk measures.
  Section 4 gives no example of a non-concave continuous distortion satisfying them, and
  none is constructed here (p² violates all four properties).
