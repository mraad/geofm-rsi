# Journal

A dated record of every step, decision, failure and correction, for the public report. Newest last.

## 2026-12-06

- **Question.** Can the improver of a geographic foundation model improve? Built on two earlier lines of
  work: geo-fm (frozen tabular foundation models against GWR) and three self-improvement experiments that
  improved the task but, except once, not the improver (see `PROPOSAL.md`).
- **Proposal written and approved** (`PROPOSAL.md`). Staged: A, harness around frozen TabICLv2; B, the
  improver edits the synthetic prior for continued pretraining.
- **Design decision: a precomputed score table.** TabICLv2 runs on the GPU host only. Every (case, policy)
  pair is scored once there; campaigns then run as table lookups. This makes hundreds of seeds cheap,
  which is what let the one earlier passing experiment (spatial-stats-lab, 512 seeds) resolve its meta
  effect. Campaigns, update, gates and replay need only NumPy.
- **Design decision: synthetic search, real audit.** Campaigns search on synthetic processes with an
  exact oracle loss. Real data is used only after freezing: the frozen champions are scored on four
  external datasets on contiguous held-out regions and on eight real datasets with block folds. This
  differs from the proposal, which also put real development folds into the search; the change keeps
  real-data cost out of every campaign and follows the "simulated truth for search, real data after
  freezing" template of the regionalization study (arXiv 2611.11669).
- **Code.** `procgen.py` (9 process families, exact oracle loss), `harness.py` (108 policies), `table.py`
  (GPU score table), `rsi.py` (campaigns, update, gates, ledger, replay), `realaudit.py`. 13 tests on the
  Mac use a linear stand-in model; one test runs a whole needs → experiment → verify cycle.
- **GPU host set up** (8 × 96 GB GPUs, tabicl 2.2.0, torch 2.15 / CUDA 13.2). Smoke test: 0.3 s per model call.
- **Failure found in the pilot.** With 8 workers, an evaluation took 27.6 s instead of about 4.6 s. Cause:
  each torch process used every CPU core (96 threads × 8 processes). Fix: cap threads at cores / workers.
  After the fix, throughput rose to 4.9 evaluations/s at 6 processes per GPU. Repeated scores were identical.
- **Pre-registration committed** (`docs/PREREG.md`) before any gate seed was scored.
- **Stage B prerequisite checked (B0).** TabICL's repository (v2.2.0, commit `0dbff3e`) includes its
  pre-training code under BSD-3. The Hugging Face checkpoints (`jingang/TabICL`) are BSD-3 too, so a
  continued-pretrained checkpoint can be shared. Entry point: `python -m tabicl.train`; it can read
  pre-generated datasets from disk (`--prior_dir`) and continue from the released weights
  (`--checkpoint_path`, `--only_load_model True`). The released stage-3 regressor recipe uses 10,000 steps
  on 4 GPUs.
- **Score table started** for seeds 1–32 (G0) and 101–132 (calibration), development and selection
  partitions: 128 shards, 48,384 evaluations, 64 workers on 8 GPUs.
- **Score table for G0 and calibration done** in 65 minutes (128 shards, 48,384 evaluations; local and remote
  hashes of all shards equal).
- **G0 passes, narrowly** (`results/g0/g0.json`, seeds 1–32). Baseline selection loss 1.622 (oracle 1.0).
  Per-seed best policy 1.467, so the headroom is 0.155, 9.6 % of the baseline (bar 5 %). The frozen
  improver captures 0.101 and leaves 35 % of the headroom (bar 33 %). The best single policy, chosen on
  development, is also the best in hindsight on selection: global context, rotated coordinates, `lagx`,
  no blend, rate target (1.479). Development and selection rank the 108 policies almost identically
  (Spearman 0.97). The power calculation hits the 512-seed cap (computed about 720).
- **What this means for G2, written before G2 runs.** With one policy best almost everywhere, a memory can
  win simply by putting that policy's changes first. If G2 passes, the honest reading is "the update
  learned a better proposal order", as in spatial-stats-lab, not open-ended improvement. The audit still
  tests whether that order transfers to sharper, noisier and unseen processes.
- **Evaluation table started**: seeds 1001–1512, development and selection (387,072 more evaluations;
  about 8–9 hours).
- **Stage B code (`stageb.py`) smoke-tested** while the table runs. Spatial processes are written in TabICL's
  saved-prior format and fed to `python -m tabicl.train`, continuing from the released regressor weights.
  Two problems found and fixed: the pretraining extras need `xgboost` (installed in a separate training
  environment, so the table's inference environment is unchanged), and TabICL's trainer requires the same
  training size for every dataset in a micro-batch, so each dataset's evaluation rows are now the 80 points
  nearest a random centre (a contiguous patch) instead of a block fold.
- **Determinism across GPUs and environments confirmed.** Zero-shot scores computed by the Stage B code on a
  different GPU and environment equal the score table to four decimals on all five regression families.
- **Training cost:** about 0.75 s per step (batch 64, 400 rows) on a shared GPU, so a 500-step continued
  pretraining run takes about six minutes.
