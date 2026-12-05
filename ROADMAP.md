# Roadmap

ProbGraph started as a from-scratch library: every algorithm derived, implemented, and
tested against an oracle that does not share its code. The library is now broad enough to
be used for its real purpose: **measuring when approximate inference is wrong, and whether
it can tell.** Exact inference gives the ground truth on every model small enough to solve,
so each approximate answer can be checked, not just trusted.

## 1. Finish and release Milestone 7 (`v0.7.0`)

Structure learning: CPDAGs, hill climbing, exact search and G² tests are on `main`. The PC
algorithm is not.

- [ ] Release `v0.7.0` with what is done. PC moves to a later release rather than
      holding this one back.
- [ ] Fix the `SIM102` lint failure in `structure/search.py`.
- [ ] Add a "How this was built" section to the README.

**Done when:** `v0.7.0` is tagged, CI is green on the full matrix, and the README's scope
section matches the code.

## 2. Check against an independent implementation

The tests use oracles written for this project. A second, external check guards against a
shared misunderstanding.

- [ ] Compare exact marginals with [pgmpy](https://pgmpy.org) on standard networks from
      the bnlearn repository (for example Asia, Alarm and Sachs), with and without evidence.
- [ ] Report the largest disagreement and the tolerance used.

**Done when:** the comparison is a script anyone can rerun, and its result is in the README.

## 3. Study: does approximate inference know when it is wrong?

Loopy belief propagation can converge to the wrong answer, and MCMC chains can agree with
each other while all being far from the truth. Both report success through their own
diagnostics (`LoopyResult.converged`, split-R̂, ESS). The question is how often those
diagnostics say "fine" when the answer is not.

- [ ] Write down the predictions and the analysis plan **before** running anything, and
      commit them.
- [ ] Sweep coupling strength, the number and length of cycles, and how extreme the
      evidence is, on models small enough for exact inference.
- [ ] For each run, record the error against the exact marginals and what the diagnostic
      reported.
- [ ] Report every result, including null results and predictions that were wrong.

**Done when:** the README leads with the question, the finding and one figure, and the
experiment can be reproduced with one command.

## Later

- The PC algorithm (Milestone 7 §3.3).
- Learning Markov network parameters.
- Continuous variables.
