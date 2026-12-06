# geofm-rsi

**Can the improver of a geographic foundation model improve? Stage A: a harness around frozen
TabICLv2. Stage B: the model's own synthetic prior.**

Status: proposal, 2026-12-06. No code. It joins [`../geo-fm`](../geo-fm/README.md) and the
self-improvement work in [`../RSI_REVIEW.md`](../RSI_REVIEW.md), and reads those projects without
modifying them.

## The central hypothesis

Two lines of work here meet at one open question.

- **geo-fm** shows that a frozen tabular foundation model, given x, y and covariates, beats arcpy GWR
  out of sample on 6 of 7 real datasets. It also shows where the model loses, and that the fixes are
  data-dependent: a rate target helps counts, neighbour-mean columns help some sets and not others,
  outside county columns help the vote by 21 % and obesity by 4.5 %, location embeddings help nowhere.
  Continued pretraining on GWR-type processes (geo-fm todo, Phase 5 step 4) is not started.
- **Three RSI projects** improved the task and, except once, failed to improve the improver:
  `recursive-improvement-lab` had no headroom, `feln-rsi` had too few seeds (v1 − v0 −4.2, SE 2.7;
  then −1.2, SE 3.0), and `spatial-stats-lab` passed G2 only on simulated fields with a known optimum,
  a deterministic proposer and 512 seeds (+0.0075, SE 0.0017, 4.4 SE). On real wells G1 failed.

The claim has two parts, as in `spatial-stats-lab`:

1. **Task level (R0).** A bounded improver that edits the harness around a frozen foundation model
   closes a measured share of the gap between the default harness and the best reachable one, on
   spatial processes and regions it did not see.
2. **Meta level (R1).** An improver updated from calibration campaigns closes a larger share than the
   frozen improver, on fresh seeds, with the same budget.

Stage B then moves the loop inside the model: the improver edits the synthetic prior that the model
is pretrained on, and the failures of each checkpoint shape the next prior.

R1 can fail in both stages. If it does, the result is kept.

### Why this pairing has a real meta question

The right harness depends on the process. A count target wants a rate transform; a binary target
wants the local blend; a smooth coefficient surface favours a global context, a sharp boundary favours
a local one. A researcher memory can therefore hold a checkable fact: which recipe for which kind of
process. The audit contains process kinds the search did not see, so the memory is tested on transfer,
not recall.

## What changed in the literature (since `RSI_REVIEW.md`, 2026-11-11)

Read at abstract level only.

| Source | What it adds |
| --- | --- |
| [TabFM-Auto](https://arxiv.org/abs/2609.37989) (Fu et al., 2026-09-29) | **Closest prior work for Stage A.** An LLM agent evolves the data pipeline around a tabular FM (cleaning, features, context selection, post-processing). Best configuration raises TabFM from 1785 to 2013 Elo on TabArena; pipelines transfer to other frozen FMs (+69 to +143 Elo). Task level; no spatial folds; no test of whether the search improves. The abstract implies, without stating, that the model is frozen and the prior unchanged. |
| [RSI taxonomy](https://arxiv.org/abs/2607.07663) (Chen et al., v2 2026-09-06) | Survey of 1,250 papers. Demonstrated self-improvement tracks a verification hierarchy, from formal verifiers down to self-assessment; collapse follows when the hierarchy is violated. No experiments. Agrees with the local finding that gains track the verifier. |
| [Dream-RSI](https://arxiv.org/abs/2609.14858) (Zheng et al., v2 2026-10-06) | Orchestration layer that evaluates exploration policies off-policy on replayed discovery history; the base agent is unchanged. No numbers in the abstract. |
| [GeoForge](https://arxiv.org/abs/2608.10494) (Xiao et al., 2026-08-11) | Training-free EO tool-use agent with three memories and safety-gated distillation. Memory-level, not model-level. No numbers in the abstract. |

No paper was found that (a) uses an improver to evolve the synthetic prior of a PFN-style model,
(b) pretrains a tabular FM on GWR, MGWR, SAR or SLX processes with a loss on local coefficients
(also reported as a gap in [`../geo-fm/docs/geofm-literature.md`](../geo-fm/docs/geofm-literature.md)),
or (c) runs a powered, paired meta-level test on a spatial foundation model.

## What already exists here

| Folder | Reusable piece | Role |
| --- | --- | --- |
| `geo-fm` | `geofm/gwfm.py` `GlobalGW` | Local coefficients from central-difference slopes, arcpy GWR field names |
| `geo-fm` | `geofm/data.py` `gwr_betas`, `gwr_grid`, `gw_logistic_grid`, `block_folds`, `real` | Synthetic grid with known coefficients; spatial block folds; 8 real sets |
| `geo-fm` | `geofm/bench_real.py` `--rate`, `--emb` (`lagx`, `outside`, SatCLIP, pdfm_lite) | The harness switches the improver will choose between |
| `geo-fm` | `results/contiguous-tabdpt` | Four external sets (Ecuador, Meuse, Chicago, California) on contiguous south / middle / north regions, with saved arcpy GWR outputs: the real audit |
| `spatial-stats-lab` | `PROPOSAL.md`, `docs/PREREG.md`, `followup.py` | Gate structure, pre-registration, fresh-seed follow-ups |
| `recursive-improvement-lab` | `reliability.py`, `updater_study.py`, `openshell/proposer.py --decision` | Reliability check, pair gate, deterministic proposer |
| `feln-rsi` | `rsi.py` | Permuted-evidence control, proxy gap, trap checks |

These are patterns, not dependencies: the new project imports geo-fm read-only and pins its source
hashes (`data.source_hashes`).

## Stage A: harness loop around frozen TabICLv2

Model: TabICLv2 (BSD-3), zero-shot. Not TabFM (non-commercial weights). Not Mitra (its wrapper
fine-tunes by default; geo-fm lesson 1).

### Cases

A case is one dataset draw with spatial block folds. Two rungs:

- **Synthetic rung (exact truth).** A new process generator that widens geo-fm's single Fotheringham
  surface (`gwr_betas`) into regimes: coefficient surface (smooth, linear, sharp boundary, regime
  patches), target (Gaussian, binary logit, Poisson with offset), noise level, sampling design
  (grid, uniform, clustered), and process family (GWR, SAR lag, SLX). The truth gives an optimum per
  case: the noise SD for RMSE (0.5 in `gwr_grid`, where TabICLv2 scores 0.682 ± 0.009 and arcpy GWR
  0.946 ± 0.034), and the Bayes log loss or deviance for binary and count targets. A share of
  possible gain is computable, as in `spatial-stats-lab`.
- **Real rung (no optimum).** Search uses the 8 `data.real` sets (block folds). The audit uses the 4
  external sets in `results/contiguous-tabdpt`, which the search never sees. Both are scored relative to
  the default harness.

### Policy: data, not code

| Field | Values |
| --- | --- |
| Context | all rows; k nearest (k chosen on dev folds); distance-weighted subsample |
| Extra columns | none; `lagx` (8-NN covariate means); outside county columns (where they exist) |
| Target transform | none; rate (y / expected, counts only); log (positive targets) |
| Binary blend | none; fixed 0.9 local; learned inside folds |
| Ensemble | 1; 4 (feature-order and seed bagging) |

3 × 3 × 3 × 3 × 2 = 162 combinations before exclusions (rate only for counts, blend only for binary); 8 proposals per campaign, so the budget binds and the
order of proposals matters.

### Fitness

- **Paired against the default harness, not against arcpy GWR.** arcpy GWR predictions exist for only
  5 seeds, and new seeds need ArcGIS Pro on a Windows machine. arcpy GWR enters only once, in
  the frozen final audit, through the saved arcpy outputs for the contiguous regions. The saved
  candidate there is TabDPT, so default TabICLv2 is re-run on those regions (inference only).
- Synthetic rung: prediction loss divided by the optimum's loss, plus coefficient-recovery error of
  the `GlobalGW` slopes against the true surface.
- Real rung: RMSE, log loss or Poisson deviance relative to default TabICLv2 on the same folds.

### Partitions

| Partition | Content | Role |
| --- | --- | --- |
| Development | Synthetic regimes A; dev folds of the 8 `data.real` sets | Shown to the proposer |
| Selection | Disjoint synthetic seeds and surface parameters; selection folds of the 8 `data.real` sets | Accept or reject only |
| Audit | Unseen regimes (sharp boundaries, regime patches, clustered sampling); the 4 external sets on contiguous regions | Scored once, after freezing |

Outside-county and embedding columns are built without audit targets. The audit reports how many
cases fall outside the development range of each case feature (the lab's world model lost on such
cases).

### Arms

- **v0:** frozen improver, no memory.
- **v1:** improver with a memory written by one fixed update from calibration campaigns.
- **Control:** v1 built from permuted outcomes. A collapsed control is reported as collapsed.

Proposers in order: the deterministic decision model (no tokens, exact replay), then an LLM in the
OpenShell sandbox only if the gates pass with the deterministic one.

## Stage B: the improver edits the model's prior

The policy becomes a prior generator: the mix of process families (GWR, MGWR, SAR, SLX, Durbin),
bandwidth and boundary-sharpness distributions, target links (Gaussian, logit, Poisson with offset),
and sampling designs. A campaign runs short continued pretraining of TabICLv2 from its open
pretraining code on draws from that prior, with an added loss on local slopes where the truth is
known.

The loop is recursive in the model sense. After each round the checkpoint is scored on held-out
synthetic processes; the process kinds where it loses most are the evidence the improver sees for the
next prior. Selection uses a cheap proxy fitness: slope and prediction loss on held-out synthetic
processes. A checkpoint is kept only if it beats zero-shot TabICLv2 and GWR on held-out real sets
(geo-fm Phase 5 gate 5), scored on the external contiguous regions against the saved arcpy GWR outputs. Each round tracks the peak and stops there, because reinforcement
self-improvement can rise and then collapse within one run
([Self-Improvement Can Self-Regress](https://arxiv.org/abs/2606.21090)).

The meta question is the same as Stage A: does a prior-editing improver updated from calibration
rounds beat the frozen one on fresh seeds?

### Compute

All training runs on the GPU host (8x RTX PRO 6000, 96 GB each). Stage A inference also runs there, which
gives more seeds than the smaller GPU machines.

- G0 measures GPU-hours per pretraining campaign. The seed count for G2 comes from a power calculation
  on the G0 variance, and the proposal is re-costed before G1 starts: seeds per day on 8 GPUs, days to
  reach the power target. If the target cannot be reached in two weeks of the GPU host, Stage B stops at G1.
- Jobs run under tmux with output written to files; torch runs with `env -u LD_LIBRARY_PATH`
  (old cuDNN on the host path). Checkpoints, ledgers and logs are copied back to the Mac after each
  round, because the host's local NVMe is ephemeral. The tmux session is removed when a stage ends.

## Evaluation protocol

Pre-register all of it before any evaluation seed runs. Use fresh seeds for every gate. Fix the
smallest effect of interest for G2 before G0.

| Gate | Question | Passes when |
| --- | --- | --- |
| G0 | Is there headroom, and what is the noise? | The best policy (Stage A) or the best prior on a coarse grid (Stage B) beats the best fixed one by more than the G2 threshold on selection; between-campaign variance of v0 measured on at least 32 seeds; cost per seed measured |
| G1 | Does bounded self-refinement work? | v0 beats the default and the control on the audit by more than 2 SE |
| Reliability | Can the memory be trusted? | Leave-one-regime-out rank agreement of the memory's ranking is at least 0.5 |
| G2 | Does the improver improve? | v1 − v0 on the audit exceeds 2 SE, seed count from the G0 power calculation, SE across campaigns |

Stage A G0 and Stage B G0 run in parallel, because the GPU host makes the Stage B cost measurement cheap.
Stage B G1 and G2 run only if Stage A G1 passes.

If G0 fails, the work stops with the result "no headroom for a meta level in this task", and that
result is kept.

Reported for every arm: share of possible gain (synthetic), proxy gap between selection and audit,
results by regime and by real dataset, and, in the final audit only, the paired difference against
arcpy GWR on geo-fm's saved seeds.

## Success criteria

- G0 and G1 pass in Stage A, and the replay reproduces every number from the ledger.
- G2 gives a decided answer in either direction: the confidence interval of v1 − v0 excludes zero, or
  it is narrower than the smallest effect of interest.
- The report says what the memory learned (for example, "rate target for counts, local context for
  sharp boundaries") and whether that held on the unseen regimes.
- Stage B: a decided G2, and a statement of whether any kept checkpoint beats zero-shot TabICLv2 on
  held-out real sets.

## Milestones

1. Process generator with exact optimum; tests against closed-form cases (linear Gaussian, logistic
   Bayes loss).
2. Stage A G0 on the full policy grid (GPU host). Clone TabICLv2's pretraining code on the GPU host; one
   pretraining campaign to measure Stage B cost and noise.
3. Campaign loop, ledger and replay with the deterministic proposer. Stage A G1.
4. Fixed update, reliability check, power calculation, Stage A G2.
5. Stage B G1 and G2 on the GPU host, if Stage A G1 passed.
6. LLM proposer in the sandbox, only if G2 passes or the owner asks.

## Not chosen

- **Earth-observation FMs (Clay v1.5, OlmoEarth).** No task here has a known-truth verifier for them;
  their outputs are embeddings, and location embeddings gave no gain in geo-fm.
- **Forecast-then-EHSA route.** The gain over seasonal naive is +0.039 ± 0.013 (TimesFM 2.5), with no
  gain on assault and battery: too little headroom to resolve a meta level.
- **Code evolution (GeoEvolve, OpenEvolve).** A different experiment that needs the sandbox and a
  memorization check; the policy grammar here is data.

## Limits

- Simulated processes are not real processes. A gain on the synthetic rung is a gain on those
  regimes. The real rung has no optimum, and on real wells `spatial-stats-lab` G1 failed.
- The Stage A grammar is hand-written. A gain is a better choice within it.
- Stage B changes model weights: a kept checkpoint is a new model, and its license follows TabICLv2's.
- Known losses that the harness may not fix: Tokyo counts (TabICLv2 rate target 1.817 ± 0.035 against
  arcpy GWR 1.643 ± 0.015 and the Poisson GLM 1.602 ± 0.018) and South California (+$690 MAE against
  GWR on contiguous regions, TabDPT).
- Prediction skill is not decision value.

## Open items for phase 0

- Clone TabICLv2's pretraining repository on the GPU host; record its commit, training entry point and
  license terms for derived checkpoints.
- Fix the smallest effect of interest for G2 and the two-week GPU-host budget before G0.
- Decide where the code lives (a new local Git repository in this folder, as `spatial-stats-lab`
  did).
- `gwr-cuda` is private; neither stage needs it, because GWR is not in the loop and the audit uses saved
  arcpy outputs.
