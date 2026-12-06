# Pre-registration: Stage A

Written and committed before any G0, calibration or evaluation seed was scored. Only the cost pilot
(`pilot.py`, throwaway seeds 9001+, development partition only) ran before this text. Any later change is
listed under "Deviations" with its date and reason; the original text is not edited.

## Question

Around a frozen TabICLv2 (tabicl 2.2.0, checkpoints `tabicl-regressor-v2-20260212`,
`tabicl-classifier-v2-20260212`, `n_estimators=4`, `random_state=0`):

- **R0 (G1).** Does a bounded improver that edits the harness beat the default harness on the audit?
- **R1 (G2).** Does an improver updated once from calibration campaigns beat the frozen improver, on fresh
  seeds, with the same budget?

## Cases (`procgen.py`)

- 400 sample locations on the unit square; two standard-normal covariates; 5 spatial block folds from a
  5 × 5 grid of cells. Every row is predicted once, out of fold.
- Search families (development, selection, audit): `gauss_smooth`, `gauss_linear`, `gauss_step`,
  `gauss_slx`, `binary_smooth`, `poisson_smooth`.
- Audit-only families: `gauss_patches`, `poisson_step`, `gauss_smooth_clustered`.
- Disjoint parameter bands per partition (length scale, noise, linear-predictor scale): development
  (0.20–0.30, 0.30–0.50, 0.8–1.0), selection (0.30–0.40, 0.50–0.70, 1.0–1.2), audit (0.10–0.20,
  0.70–0.90, 1.2–1.4). The audit holds the sharpest and noisiest processes.
- Fitness: out-of-fold loss divided by the oracle's loss on the same rows (the oracle predicts the true
  mean), capped at 10. Loss: squared error, log loss, Poisson deviance. A policy's case score is a mean over
  the partition's families. The oracle scores 1.0, so the share of possible gain is
  (baseline − winner) / (baseline − 1).

## Policies (`harness.py`)

Five fields, 108 policies: context (global, local quadrant models), coordinates (xy, xy plus rotated axes,
none), neighbour feature (none, `lagx`, `lagy`), blend weight of a 16-nearest-neighbour local estimate
(0, 0.5, 0.9), target (raw, rate; rate applies to poisson cases only). Baseline: global, xy, none, 0, raw
(geo-fm's default TabICLv2 with coordinates).

## Campaigns (`rsi.py`)

- 5 proposals per campaign; each proposal changes one field of the champion. A proposal is screened on
  development loss and accepted on selection loss if no family regresses by more than 25 % against the
  baseline.
- **v0:** a seeded shuffle of the 13 single-field changes. **v1:** the memory's ranked changes first,
  then the rest in v0's order. The memory is one fixed update: mean development gain per change over the
  calibration campaigns (no work denominator).
- **Controls:** `blind` (v0's accept decisions replayed from a permutation of the real outcomes) and
  `v1_permuted` (a shuffled memory of the same length).
- The audit is read only after a campaign is frozen. `rsi.py needs` lists the audit scores the experiment
  will read; those are computed after the champions are fixed.

## Gates

| Gate | Passes when |
| --- | --- |
| G0 | Headroom (baseline minus per-seed best policy on selection) is at least 5 % of the baseline loss, and v0 leaves at least one third of it. Measured on development and selection only. |
| G1 | v0 beats the baseline and the `blind` control on the audit, each by more than 2 SE |
| Reliability | Leave-one-seed-out rank agreement of the memory is at least 0.5 |
| G2 | v1 beats v0 and `v1_permuted` on the audit, each by more than 2 SE, and the memory is reliable |

- Smallest effect of interest for G2: 10 % of the G0 headroom.
- G2 seed count: from G0, n = (2.8 · sd · √2 / effect)², between 32 and 512.
- SE is the standard error of the paired difference across seeds.
- If G0 fails, the work stops with "no headroom for a meta level in this task".

## Seeds

- G0: grid seeds and floor seeds 1–32 (development and selection only).
- Calibration: 101–132. Evaluation: 1001 onward, as many as the G0 power calculation asks for.
- Real audit (after freezing): the four external contiguous-region sets with saved arcpy GWR predictions,
  and the seven geo-fm real sets with block-fold seeds 0–4. No gate; reported against the baseline and arcpy GWR.

## Cost (from the pilot)

From `results/pilot/pilot.json` (8 GPUs, development cases of seeds 9001+, every ninth policy):

| Processes per GPU | Evaluations per second | Seconds per evaluation in a worker |
| --- | --- | --- |
| 1 | 1.25 | 4.6 |
| 3 | 3.05 | 5.0 |
| 6 | 4.91 | 6.1 |

- An evaluation is one (case, policy) pair: 5 folds, and 20 model calls for local context. A global-context
  evaluation takes about 1.5 s on one idle GPU, local context about 5.5 s.
- Each worker caps its CPU threads at cores / workers. Without the cap, 8 workers ran at 27.6 s per
  evaluation (each torch process took every core).
- A repeated score on the same GPU was bit-identical for 6 of 6 pairs. Determinism across GPUs was not tested;
  every table shard is scored by one worker on one GPU.
- Plan: 8 processes per GPU. A seed's development and selection shards hold 756 evaluations, about
  2 minutes of the whole host. G0 plus calibration (64 seeds) is about 2–3 hours; 512 evaluation seeds
  would be about 18 hours.

## Deviations

None yet.
