# Acceptance evidence, Milestones 1–6

Each milestone's acceptance criteria, with the tests that show it was met. Moved here from the README unchanged. The criteria themselves are in each milestone's spec in this folder.

## Milestone 1 acceptance

| Criterion | Evidence |
|---|---|
| Every valid DAG has a valid topological ordering | `test_dag.py::test_invariants_hold_under_random_insertions` (G2 on random graphs) |
| Cycle insertion fails without modifying the graph | `test_dag.py` (G5 snapshot comparison on every rejected insertion) |
| Every CPD validates its domain, shape and normalisation | `test_cpd.py` (spec table, plus randomised perturbation tests) |
| A complete model passes graph/CPD consistency checks | `test_bayesian_network.py` (B1, B2, B6 tests) |
| Joint probabilities agree with hand-calculated examples | `test_bayesian_network.py::test_joint_probability_matches_hand_calculation` |
| Exhaustive probabilities sum to one on small valid networks | `test_bayesian_network.py::test_random_networks_define_valid_joint_distributions` |
| Fixed-seed ancestral sampling is reproducible | `test_ancestral_sampling.py` (S3 tests, including stream consistency) |
| Empirical frequencies agree statistically with theory | `test_ancestral_sampling.py` (Bernstein-bounded frequency tests, 20 random networks) |
| Mathematical proofs and algorithm explanations are documented | `docs/mathematics/` (P1–P4) |
| The package installs and passes all CI checks | `.github/workflows/ci.yml` (lint, types, tests on 3.11–3.13; wheel and sdist installed fresh; oldest dependency versions) |

The Milestone 1 spec (v0.3) gives $P(T=1)=0.3615$ for the fixture. The correct
value is $0.3565$, and the tests use the corrected value.

## Milestone 2 acceptance

| Criterion | Evidence |
|---|---|
| The factor algebra laws (F5–F8) hold on random factors | `test_factors.py` (each operation checked cell by cell against its definition, and each law property-tested) |
| The product of CPD factors reproduces the M1 joint | `test_model_factors.py` (fixtures and 40 random networks) |
| VE matches enumeration on every random query/evidence/order tested | `test_variable_elimination.py` (100 random problems × 6 orders), `test_elimination_order.py`, `test_pruning.py` |
| The elimination order changes cost but never answers | `test_elimination_order.py::test_order_changes_cost_but_not_the_answer` (naive Bayes: 40 vs 4092 cells, identical posteriors); measured traces equal graph predictions (V8) |
| Zero-probability evidence fails explicitly | `ZeroProbabilityEvidenceError` from `query`, `InsufficientSamplesError` from the samplers. The one documented exception is the opt-in `prune_evidence` (`d_separation.md` §9) |
| d-separation agrees with the moral-ancestral criterion on every DAG with ≤ 5 nodes | `test_d_separation_oracles.py` (all 1,024 five-node DAGs up to relabelling, 81,920 queries), plus all 543 four-node labelled DAGs against literal trail enumeration |
| d-separation is numerically sound and generically complete | `test_d_separation_oracles.py::test_soundness_and_generic_completeness`; the XOR network shows that completeness is only generic |
| Pruning never changes an answer | `test_pruning.py` (barren: V7 on 80 random problems); `test_requisite_evidence.py` (requisite evidence, whenever $P(e)>0$) |
| Proofs P5–P8 are documented | `docs/mathematics/` (the table above) |
| `v0.2.0` installs fresh and passes CI | `.github/workflows/ci.yml` (unchanged gates, plus both examples) |

The Milestone 2 spec (v1.0) printed $P(L{=}1,U{=}1)$ as 0.142012. The exact value is
$11361/80000=0.1420125$, and the tests compare against exact fractions.

## Milestone 3 acceptance

| Criterion | Evidence |
|---|---|
| `LogFactor` matches `DiscreteFactor` under exp, and never overflows or produces NaN | `test_log_factor.py` (every operation against probability space; laws directly at magnitudes around ±500; 2⁻¹¹⁰⁰ and $Z\approx10^{400}$) |
| The F3 underflow regression is fixed | `test_log_space_inference.py` and `test_junction_tree_evidence.py` (P(C \| e) = [0.5, 0.5], log P(e) ≈ −784.91; probability space pinned as unreliable) |
| Markov networks: $Z$ for F2 is 7,201,840; separation implies independence | `test_markov_network.py` (exact fractions; the global Markov property and generic completeness on random models) |
| BN → MN keeps the distribution; the lost collider independence is shown | `test_markov_network.py` (Proposition 3 on random DAGs; Proposition 4 over all 543 four-node DAGs) |
| Clique trees satisfy the running intersection property | `test_clique_tree.py` (brute-force RIP, the closed form $\sum\lvert C_i\rvert-n$, and an independent Kruskal maximum spanning tree); `test_chordal.py` (OEIS A058862 counts on all graphs up to 6 vertices) |
| One calibration reproduces the M2 posteriors and F2's marginals as exact fractions | `test_junction_tree.py`, `test_junction_tree_evidence.py` |
| Calibrated marginals equal VE on random BNs and MNs, with and without evidence | the same files (180+ random models, every root and elimination order) |
| Calibration is cheaper than repeated VE when evidence is downstream | `test_junction_tree_evidence.py` (4–10×). The no-evidence counter-case, where pruned VE wins, is also pinned. |
| Proofs P9–P13 are documented | `docs/mathematics/` (the table above) |
| `v0.3.0` installs fresh and passes CI | `.github/workflows/ci.yml` (unchanged gates, plus all three examples) |

Measuring and testing during M3 changed the spec three times (now v1.3). Probability space
was found to *silently* return wrong posteriors, not merely raise. Variable elimination
therefore defaults to log space. And the cost claim C7 holds only when evidence is
downstream.

## Milestone 4 acceptance

| Criterion | Evidence |
|---|---|
| `Dataset` validates states, uses only `None` for missing, and counts exactly | `test_dataset.py` (counts against brute force on random data; MCAR rates within Bernstein bounds, independent of the values) |
| The MLE matches F1 exactly, and no valid perturbation increases the likelihood | `test_likelihood.py` (exact fractions; random perturbations inside the simplex) |
| Learning from sampled data recovers the generating parameters within proven bounds | `test_recovery.py` (F2; every entry within its Bernstein bound; the $1/\sqrt{N(u)}$ rate; Wilks' $\chi^2_d$) |
| Dirichlet posterior means and MAP match their closed forms; $\alpha\to0$ gives the MLE | `test_dirichlet.py` (quadrature oracles; tallies; the convex combination) |
| The gamma formula equals sequential prediction; BDeu is score-equivalent | `test_marginal_likelihood.py` (F5; random orderings; summing to 1 over all datasets; covered-edge reversals under BDeu and BDe) |
| EM's first iteration on F3 is exact; the likelihood never decreases | `test_em.py` (23/48, 18/23, 1/5; expected counts against enumeration; monotone objectives with and without priors) |
| EM agrees with brute-force EM; the symmetric fixed point and its escape are shown | `test_em_oracles.py` (iteration by iteration; Theorem 2's formula; label switching; MCAR recovery; MAR vs MNAR) |
| Proofs P14–P17 are documented | `docs/mathematics/` (the table above) |
| `v0.4.0` installs fresh and passes CI | `.github/workflows/ci.yml` (unchanged gates, plus all four examples) |

Testing during M4 corrected the spec twice (now v1.2): with a prior, EM's posterior-mean
step does not make the log-likelihood monotone (it makes a shifted log-posterior monotone),
and BIC's equal-parameter-count condition always holds for equivalent structures. It also
found that `with_missing` and `AncestralSampler` with the same seed shared their uniforms,
so the "MCAR" mask depended on the values. That is fixed.

## Milestone 5 acceptance

| Criterion | Evidence |
|---|---|
| Unrolling is exact, and sampled sequences pass statistical tests | `test_hmm.py` (the joint against the HMM formula for every assignment; transition and emission frequencies within Bernstein bounds) |
| Filtering, smoothing, pairwise posteriors and the likelihood match brute force and the unrolled junction tree | `test_forward_backward.py`, `test_smoothing.py` (F1 as exact fractions; all $K^T$ paths; `JunctionTree` on the unrolled network) |
| 5,000-step sequences are exact where the textbook recursion fails | `test_forward_backward.py` (F4 against exact rationals; the stuck subnormal); extreme models found by search, against log-space VE |
| Prediction converges at the proven rate | `test_smoothing.py` (exactly $\frac12+0.4^k(\ldots)$; convergence to the stationary distribution) |
| MPE by max-product VE; Viterbi equals the unrolled MPE and brute force | `test_max_product.py` (F5; 80 random networks), `test_viterbi.py` |
| Posterior decoding can return an impossible path | `test_viterbi.py` (F2; each decoder optimal for its own criterion) |
| Baum–Welch: F3 exactly; the objective never decreases; counts match M4 on the unrolled network | `test_baum_welch.py`, `test_baum_welch_oracles.py` (brute-force EM step by step; relabelling; Theorem 1) |
| Proofs P18–P22 are documented | `docs/mathematics/` (the table above) |
| `v0.5.0` installs fresh and passes CI | `.github/workflows/ci.yml` (unchanged gates, plus all five examples) |

Testing during M5 changed the spec three times (now v1.3):
- Linear scaling in forward–backward was replaced by log space, after a search of extreme
  models found it wrong by up to 1.0.
- The symmetric Baum–Welch fixed point also needs a stationary π.
- M4's EM fills in missing observations where Baum–Welch sums them out. Both are valid, with
  the same fixed points.

## Milestone 6 acceptance

| Criterion | Evidence |
|---|---|
| Gibbs full conditionals are the brute-force conditionals and use only the Markov blanket | `test_gibbs.py` (random BNs and MNs with evidence; the blanket d-separates; extreme CPDs) |
| Every sampler's exact kernel is stationary; MH satisfies detailed balance | `test_mcmc_kernels.py`, `test_metropolis.py`, `test_blocked_gibbs.py` (kernels built from the joint table) |
| Gibbs and MH estimates lie within exact CLT bounds | the same files (tolerances from the fundamental matrix; variance calibration over 200 chains) |
| Peskun's ordering holds exactly | `test_metropolis.py` (F4, and every random binary model; a three-state counterexample) |
| The diagnostics match the closed forms and detect F2 and F3 | `test_diagnostics.py` (two-state chains; τ for F1 and F2; MCSE coverage; R̂ statistics) |
| The particle likelihood is unbiased, and its log is biased low | `test_particle_filter.py` (F5 under every resampling scheme, even one particle; the 1/N bias) |
| Without resampling the weights degenerate | `test_particle_filter.py`, `test_particle_dbn.py` (also the 1/√N rate and ten entangled chains) |
| Proofs P23–P27 are documented | `docs/mathematics/` (the table above) |
| `v0.6.0` passes the full CI matrix | `.github/workflows/ci.yml`, run on demand on Linux and macOS before tagging |
