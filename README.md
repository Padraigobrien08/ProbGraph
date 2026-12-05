# ProbGraph

Discrete probabilistic graphical models built from first principles: Bayesian
networks and Markov networks, factorisation, sampling, d-separation, variable
elimination, clique trees and message passing, all computed in log space; learning
their parameters and structure from data, including data with missing values; hidden
Markov models and dynamic Bayesian networks over time; and approximate inference by MCMC and
particle filtering, with convergence diagnostics. No graph or
graphical-model library is used, and NumPy is used only for array storage and
arithmetic. Every algorithm comes with a written mathematical justification and
with tests designed to fail if the implementation is subtly wrong.

**Status:** `v0.6.0`, which completes Milestone 6: approximate inference by sampling (Gibbs,
Metropolis–Hastings and blocked Gibbs, with MCMC diagnostics, and particle filtering).
Earlier releases: `v0.5.0` (Milestone 5: temporal models), `v0.4.0` (Milestone 4: learning
from data), `v0.3.0`
(Milestone 3: message passing), `v0.2.0` (Milestone 2: conditional independence, evidence and
exact inference) and `v0.1.0` (Milestone 1: representation, factorisation and sampling).

In progress on `main` (unreleased, Milestone 7: structure learning): CPDAGs and Markov
equivalence, greedy hill climbing, exact search for small networks, and G² independence
tests. The PC algorithm is not implemented yet.
What comes next is in [`ROADMAP.md`](ROADMAP.md).

> **Changed in v0.3.0:** `VariableElimination` now computes in log space by default. In
> v0.2.0, enough evidence to push P(e) below float64's range (about 10⁻³²⁴) could make it
> raise an error for possible evidence, or silently return a wrong posterior. Results that
> did not underflow are unchanged. `space="probability"` restores the old behaviour.

## Install

```bash
git clone <this repository> && cd ProbGraph
uv venv && uv pip install -e ".[dev]"   # or: python -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

Requires Python ≥ 3.11 and NumPy ≥ 1.26.

## Quick start

```python
import numpy as np
from probgraph import BayesianNetwork, DiscreteVariable, TabularCPD

rain = DiscreteVariable("Rain", ("no", "yes"))
accident = DiscreteVariable("Accident", ("no", "yes"))
traffic = DiscreteVariable("Traffic", ("no", "yes"))

model = BayesianNetwork(
    [rain, accident, traffic],
    edges=[("Rain", "Traffic"), ("Accident", "Traffic")],
)

# values.shape == (|child|, |parent_1|, ..., |parent_k|)
# P(Traffic=yes | Rain, Accident): rows are Rain=no/yes, columns are Accident=no/yes.
t_yes = np.array([[0.10, 0.70], [0.80, 0.95]])
model.add_cpd(TabularCPD(rain, (), [0.7, 0.3]))
model.add_cpd(TabularCPD(accident, (), [0.9, 0.1]))
model.add_cpd(TabularCPD(traffic, (rain, accident), np.stack([1 - t_yes, t_yes])))

model.joint_probability({"Rain": "yes", "Accident": "no", "Traffic": "yes"})  # 0.216
model.sample(3, seed=0)  # [{'Rain': 'no', 'Accident': 'no', 'Traffic': 'no'}, ...]
model.n_free_parameters  # 6, compared with 7 for an unrestricted joint
```

Inference on the same model:

```python
from probgraph import VariableElimination

ve = VariableElimination(model)
ve.query(["Accident"], {"Traffic": "yes"}).value({"Accident": "yes"})  # 5/23 ≈ 0.217
print(ve.query(["Accident"], {"Traffic": "yes"}))
# Accident  φ
# no        0.782609
# yes       0.217391
ve.probability_of_evidence({"Traffic": "yes"})  # 0.3565
model.graph.d_separated({"Accident"}, {"Rain"})  # True: the collider is unobserved
model.graph.d_separated({"Accident"}, {"Rain"}, given={"Traffic"})  # False
```

Every marginal at once with a junction tree, and an undirected model:

```python
from probgraph import DiscreteFactor, MarkovNetwork
from probgraph.inference import JunctionTree

JunctionTree(model, {"Traffic": "yes"}).marginals()  # P(Rain | e) and P(Accident | e) together

a, b = DiscreteVariable("A", ("0", "1")), DiscreteVariable("B", ("0", "1"))
mn = MarkovNetwork([a, b], [DiscreteFactor([a, b], [[30, 5], [1, 10]])])
mn.partition_function()  # 46.0
mn.query(["A"]).value({"A": "1"})  # 11/46 ≈ 0.239
```

Learning the parameters back from data, with or without missing values:

```python
from probgraph.learning import Dataset, DirichletPrior, ExpectationMaximisation
from probgraph.learning import bayesian_estimate, bic, maximum_likelihood

data = Dataset.from_samples(model, model.sample(5000, seed=1))
learned = maximum_likelihood(model, data)  # uses the graph only; the CPDs come from counts
learned.cpds["Traffic"].probability("yes", {"Rain": "no", "Accident": "yes"})  # 0.684 (truth 0.70)

small = Dataset.from_samples(model, model.sample(30, seed=1))
# Rain=yes with Accident=yes never occurs in 30 rows: the MLE raises, and Laplace gives the prior mean.
bayesian_estimate(model, small, DirichletPrior.uniform(1.0))  # that column becomes [0.5, 0.5]

result = ExpectationMaximisation(model, data.with_missing(0.3, seed=2)).run(seed=0)
result.converged, result.iterations  # (True, 23); result.log_likelihood never decreases

bic(model, data) > bic(BayesianNetwork(model.variables, [("Rain", "Traffic")]), data)  # True
```

Sequences with a hidden Markov model:

```python
from probgraph.temporal import BaumWelch, ForwardBackward, HiddenMarkovModel, viterbi

weather = DiscreteVariable("Weather", ("rain", "dry"))
umbrella = DiscreteVariable("Umbrella", ("umbrella", "none"))
hmm = HiddenMarkovModel(
    weather,
    umbrella,
    initial=[0.5, 0.5],
    transition=[[0.7, 0.3], [0.3, 0.7]],
    emission=[[0.9, 0.1], [0.2, 0.8]],
)
fb = ForwardBackward(hmm, ["umbrella", "umbrella"])
fb.filtered[1, 0], fb.smoothed[0, 0]  # P(rain_2 | u1, u2) = P(rain_1 | u1, u2) = 621/703
fb.predict(1)[0, 0]  # 0.6533: tomorrow, forgetting at rate 0.4
viterbi(hmm, ["umbrella", "umbrella", "none", "umbrella", "umbrella"])[0]
# ['rain', 'rain', 'dry', 'rain', 'rain']

sequences = [hmm.sample(60, seed=s)[1] for s in range(30)]
bw = BaumWelch(weather, umbrella, sequences, tolerance=1e-4, max_iterations=1000)
fit = bw.run(seed=0)  # converges after 326 iterations; compare states up to relabelling
```

Sampling, with error bars that account for correlation:

```python
from probgraph.mcmc import GibbsSampler, monte_carlo_standard_error, split_r_hat

chains = [GibbsSampler(model, {"Traffic": "yes"}, seed=s).run(5000, burn_in=100) for s in range(4)]
accident = [c.indicator("Accident", "yes") for c in chains]
accident[0].mean(), monte_carlo_standard_error(accident[0])  # 0.219 ± 0.007 (exact 5/23)
split_r_hat(accident)  # 1.0003: the four chains agree
```

Six complete walkthroughs:

- [`examples/rain_accident_traffic.py`](examples/rain_accident_traffic.py) (M1): the
  exact joint table, sampled frequencies compared with exact probabilities, and
  explaining away.
- [`examples/late_for_work.py`](examples/late_for_work.py) (M2): d-separation, exact
  posteriors, elimination cost and pruning, and sampling estimates checked against
  the exact answers.
- [`examples/misconception.py`](examples/misconception.py) (M3): a Markov network's
  partition function, triangulating a 4-cycle, one calibration for every marginal,
  loopy BP converging to the wrong answer, and why log space matters.
- [`examples/learning_traffic.py`](examples/learning_traffic.py) (M4): learning the
  late-for-work network back from samples, smoothing small samples, EM with 30% of values
  missing, and ranking structures by BIC.
- [`examples/umbrella_world.py`](examples/umbrella_world.py) (M5): filtering, smoothing and
  prediction, why the sweeps run in log space, Viterbi against day-by-day decoding,
  Baum–Welch, and two weather systems entangled by one umbrella.
- [`examples/sampling.py`](examples/sampling.py) (M6): Gibbs with honest error bars, a chain
  that looks converged but is not (caught by R̂, cured by blocking), Metropolis–Hastings
  beating Gibbs, and particle filtering of ten entangled chains.

## API

| Class | Represents | Key guarantees |
|---|---|---|
| `DiscreteVariable(name, states)` | a finite random variable | immutable; states are ordered and unique; at least one state |
| `DAG(nodes, edges)` | directed acyclic graph | an edge that would create a cycle is rejected and the graph is left unchanged; parents/children and ancestors/descendants always agree; topological order is deterministic |
| `TabularCPD(variable, parents, values)` | $p(X\mid U_1..U_k)$ | shape, finiteness, nonnegativity and per-column normalisation (`atol=1e-10`) are checked; storage is read-only; lookups are by parent name |
| `BayesianNetwork(variables, edges)` | $\prod_i p(x_i\mid\mathrm{pa}_i)$ | CPD parents must equal the graph's parents; variables must match the model's definitions; queries re-validate after any change and require complete assignments |
| `AncestralSampler(model, seed)` | i.i.d. draws from the joint | samples in topological order; inverse-CDF draws by hand; reproducible; `sample(a) + sample(b) == sample(a+b)` |
| `DiscreteFactor(variables, values)` | a nonnegative table $\phi(x_S)$ | product aligns by *name*, never by axis position; `marginalise`, `reduce`, `normalise`; immutable; overflow raises |
| `VariableElimination(model)` | exact $P(Q\mid e)$ and $P(e)$ | equals enumeration for every elimination order; log space and min-fill by default; barren pruning by default, evidence pruning opt-in; `query_trace` shows the cost; impossible evidence raises, tiny evidence does not |
| `DAG.d_separated(xs, ys, given)` | $X\perp_G Y\mid Z$ | Bayes ball in $O(\lvert V\rvert+\lvert E\rvert)$; agrees with the moralised-ancestral criterion |
| `RejectionSampler`, `LikelihoodWeighting` | sampling estimates of $P(Q\mid e)$ | return the estimate, $\hat P(e)$ and the effective sample size; raise when no sample carries information |
| `LogFactor(variables, log_values)` | $\log\phi(x_S)$ | products add; log-sum-exp never overflows or produces NaN; `-inf` is a structural zero; never mixes with `DiscreteFactor` |
| `MarkovNetwork(variables, factors)` | $\frac1Z\prod_k\phi_k$ | $\log Z$ in log space, so $Z\approx10^{400}$ is fine; separation implies independence; `BayesianNetwork.to_markov_network()` keeps the distribution |
| `triangulate`, `is_chordal`, `maximal_cliques` | chordal graphs | recognition by maximum cardinality search, with every returned order verified; agrees with the definition on all graphs up to 6 vertices |
| `CliqueTree.from_elimination(graph, order)` | a junction tree | running intersection property; the cliques are exactly the maximal cliques; maximum-weight spanning tree |
| `JunctionTree(model, evidence)` | every $P(x\mid e)$ at once | Shafer–Shenoy in log space; $2(k-1)$ messages; exact; $\log P(e)$ for free; cross-clique queries refused |
| `LoopyBeliefPropagation(model)` | approximate marginals | exact on trees; on cycles it may converge to wrong beliefs or oscillate; `converged` is reported honestly |
| `learning.Dataset(variables, rows)` | observations, `None` for missing | validated once; immutable; exact `counts`; `with_missing` is MCAR, even with the sampler's seed |
| `learning.maximum_likelihood(structure, data)` | $\hat\theta=N(x,u)/N(u)$ | exact count ratios; unseen parent configurations raise unless `unseen="uniform"`; complete data only |
| `learning.bayesian_estimate(structure, data, prior)` | the Dirichlet posterior mean or MAP | `DirichletPrior.uniform`, `bdeu` or `explicit`; MAP refused when any $\alpha<1$ |
| `learning.log_marginal_likelihood(structure, data, prior)` | $\log P(D\mid G)$ | the gamma closed form, equal to sequential prediction; BDeu is score-equivalent |
| `learning.ExpectationMaximisation(structure, data, prior)` | parameters from incomplete data | E-step by junction tree, one per distinct observed pattern; the objective never decreases; the full history is reported |
| `learning.bic`, `family_scores`, `score_structures` | structure scores | BIC and BDeu; one term per family; equivalent structures tie |
| `VariableElimination.most_probable_explanation(e)` | $\arg\max_xP(x,e)$ | max-sum elimination and traceback; exact in every order; never prunes barren nodes |
| `temporal.HiddenMarkovModel(...)` | a homogeneous discrete HMM | validated tables; exact unrolling; sampling; the stationary distribution when it is unique |
| `temporal.ForwardBackward(model, ys)` | filtered, smoothed, pairwise, predicted beliefs | $O(TK^2)$ in log space; exact for 5,000+ steps; missing observations are `None` |
| `temporal.viterbi`, `posterior_decode` | decoding | Viterbi is the unrolled MPE; posterior decoding maximises expected correct steps |
| `temporal.BaumWelch(...)` | HMM parameters from sequences | tied EM; the objective never decreases; many sequences; pseudocounts |
| `temporal.DynamicBayesianNetwork(initial, transition)` | a 2-TBN | derived interface that d-separates past and future; exact unrolling |
| `mcmc.GibbsSampler`, `MetropolisHastings`, `BlockedGibbsSampler` | MCMC for BNs and MNs | Markov-blanket conditionals in log space; every kernel exactly stationary; reproducible streams |
| `mcmc.effective_sample_size`, `monte_carlo_standard_error`, `split_r_hat` | diagnostics | Geyer's τ; calibrated error bars; R̂ that is `inf` for stuck chains |
| `temporal.ParticleFilter(dbn, evidence, n)` | filtering by simulation | an unbiased likelihood estimate; joint estimates that capture entanglement; cost linear in the slice |

All library errors derive from `probgraph.exceptions.ProbGraphError`.

## Mathematics

Each implementation step is justified in [`docs/mathematics/`](docs/mathematics/):

| Document | Content |
|---|---|
| [factorisation.md](docs/mathematics/factorisation.md) | **P1**: chain rule plus local Markov property gives the DAG factorisation; worked collider example; explaining away |
| [dag_algorithms.md](docs/mathematics/dag_algorithms.md) | correctness of cycle rejection, ancestor/descendant search and Kahn's algorithm; the nilpotent-adjacency test oracle |
| [conditional_probability_tables.md](docs/mathematics/conditional_probability_tables.md) | CPDs as one simplex point per parent configuration; axis convention; tolerance policy |
| [joint_normalisation.md](docs/mathematics/joint_normalisation.md) | **P2**: locally normalised CPDs give a globally normalised joint; corollaries used as tests |
| [ancestral_sampling.md](docs/mathematics/ancestral_sampling.md) | **P3**: inverse-CDF lemma and proof that ancestral sampling is exact; Bernstein-based test tolerances |
| [parameter_reduction.md](docs/mathematics/parameter_reduction.md) | **P4**: parameter counting, telescoping for complete DAGs, Jacobian-rank experiment |
| [factor_algebra.md](docs/mathematics/factor_algebra.md) | **P5**: factors as functions; the product as broadcasting; laws F5–F10, including distributivity |
| [variable_elimination.md](docs/mathematics/variable_elimination.md) | **P6**: correctness and order independence; cost in terms of width; barren nodes and ancestral pruning |
| [elimination_orders.md](docs/mathematics/elimination_orders.md) | interaction graph = moral graph; factor elimination = vertex elimination; heuristics optimal on forests and chordal graphs |
| [d_separation.md](docs/mathematics/d_separation.md) | **P7**: Bayes ball and the walk lemma; the moralised-ancestral criterion; soundness; generic completeness (XOR); graphoid axioms; requisite evidence |
| [sampling_inference.md](docs/mathematics/sampling_inference.md) | **P8**: rejection sampling; likelihood weighting as importance sampling; bias of the ratio estimator; effective sample size |
| [log_space.md](docs/mathematics/log_space.md) | **P9**: the max-shift lemma for log-sum-exp; the factor laws transfer through the exp isomorphism; exact zero detection |
| [markov_networks.md](docs/mathematics/markov_networks.md) | **P10**: Gibbs distributions; the global Markov property; moralisation keeps the distribution but loses collider independences; no DAG captures the 4-cycle |
| [clique_trees.md](docs/mathematics/clique_trees.md) | **P11**: triangulation, perfect elimination orderings, maximum cardinality search, maximal cliques; clique trees exist exactly for chordal graphs; junction trees are the maximum-weight spanning trees |
| [message_passing.md](docs/mathematics/message_passing.md) | **P12**: Shafer–Shenoy messages as partial eliminations; beliefs are marginals; evidence; measured cost against variable elimination |
| [loopy_bp.md](docs/mathematics/loopy_bp.md) | **P13**: exact on trees; double counting on cycles; damping keeps the fixed points; convergence is not accuracy |
| [likelihood.md](docs/mathematics/likelihood.md) | **P14**: counts are sufficient; the likelihood decomposes by column; the MLE by Gibbs' inequality; Bernstein bounds; misspecification; Wilks |
| [dirichlet.md](docs/mathematics/dirichlet.md) | **P15**: conjugacy; posterior mean and MAP; the marginal likelihood as a ratio of normalising constants, equal to sequential prediction; BDeu score equivalence |
| [em.md](docs/mathematics/em.md) | **P16**: MAR; Jensen's bound; expected counts; monotonicity; fixed points are stationary; MAP-EM; the symmetric latent-class fixed point |
| [model_selection.md](docs/mathematics/model_selection.md) | **P17**: BIC as a Laplace approximation; decomposability; score equivalence by the entropy chain rule; consistency via Wilks |
| [markov_chains.md](docs/mathematics/markov_chains.md) | **P18**: HMMs as unrolled networks; tied parameters; stationary distributions and closed classes; geometric forgetting |
| [forward_backward.md](docs/mathematics/forward_backward.md) | **P19**: filtering, smoothing and prediction; why the recursion runs in log space; equivalence with Shafer–Shenoy |
| [max_product.md](docs/mathematics/max_product.md) | **P20**: semirings; max-product VE and traceback; why barren pruning fails for MPE; Viterbi; posterior decoding versus MAP |
| [baum_welch.md](docs/mathematics/baum_welch.md) | **P21**: tied EM; two valid treatments of missing observations; label switching; the symmetric saddle |
| [dbn.md](docs/mathematics/dbn.md) | **P22**: 2-TBNs; the interface d-separates past and future; entanglement |
| [mcmc.md](docs/mathematics/mcmc.md) | **P23**: stationarity, detailed balance, Metropolis–Hastings; the exact asymptotic variance via the fundamental matrix; Peskun's ordering |
| [gibbs.md](docs/mathematics/gibbs.md) | **P24**: full conditionals from the Markov blanket; scans; initialisation; how determinism breaks Gibbs |
| [diagnostics.md](docs/mathematics/diagnostics.md) | **P25**: autocorrelation, τ, ESS and MCSE; split-R̂; what diagnostics cannot see |
| [particle_filtering.md](docs/mathematics/particle_filtering.md) | **P26**: the bootstrap filter; the unbiased likelihood estimator; degeneracy and resampling |
| [blocked_gibbs.md](docs/mathematics/blocked_gibbs.md) | **P27**: exact block conditionals; why blocking cures near-determinism |

The specifications are in [`docs/specs/`](docs/specs/): [Milestone 2](docs/specs/milestone-2.md),
[Milestone 3](docs/specs/milestone-3.md), [Milestone 4](docs/specs/milestone-4.md),
[Milestone 5](docs/specs/milestone-5.md) and [Milestone 6](docs/specs/milestone-6.md).
The evidence that each milestone met its acceptance criteria is in
[`docs/specs/acceptance.md`](docs/specs/acceptance.md).

## Development

```bash
.venv/bin/pytest                      # 5212 tests, about 100 s
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy                        # strict mode, src/ only
.venv/bin/python examples/rain_accident_traffic.py
.venv/bin/python examples/late_for_work.py
.venv/bin/python examples/misconception.py
.venv/bin/python examples/learning_traffic.py
.venv/bin/python examples/umbrella_world.py
.venv/bin/python examples/sampling.py
```

CI runs on Linux (Python 3.11–3.13, the oldest supported dependencies, and fresh wheel and
sdist installs) for every push and pull request. The full Linux and macOS matrix runs on
demand, with `gh workflow run CI`, on each release commit before it is tagged.

## Scope and limitations

Out of scope so far:
- continuous variables (Gaussian HMMs, Kalman filters);
- marginal MAP (maximising some variables while summing out others);
- Hamiltonian Monte Carlo, adaptive MCMC, particle smoothing and particle MCMC;
- constraint-based structure discovery (the PC algorithm); hill climbing and exact search
  are on `main` but not yet released;
- learning Markov network parameters;
- data missing not at random (EM assumes MAR).

Known limitations:
- `JunctionTree.query` answers joint queries only over variables that share a clique. Use
  `VariableElimination` for the rest.
- Loopy belief propagation has no accuracy guarantee on graphs with cycles. The tests show it
  converging to badly wrong beliefs, and oscillating forever without damping.
- EM finds a local optimum that depends on its start; for latent variables, the classes are
  identified only up to relabelling. Each iteration builds one junction tree per distinct
  pattern of observed values, so it is slow when almost every row is different.
- Baum–Welch shares EM's local optima and label switching, and converges slowly when the
  observations carry little information about the states. Near its symmetric saddle a
  tolerance-based stop can report convergence far below the optimum: use several starts.
- Exact DBN inference costs grow exponentially with the interface (entanglement). Use
  `ParticleFilter` instead.
- MCMC diagnostics can be fooled: one chain may look converged while far from the truth.
  Run several chains from different starts, and block strongly coupled variables.
- Exhaustive enumeration appears only as a test oracle.

## Licence

[MIT](LICENSE)
