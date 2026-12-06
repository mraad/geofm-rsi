"""Stage B: continued pretraining of TabICLv2 on a recipe of spatial processes.

python stageb.py prior --recipe default --datasets 32000 --seed 1 --out work/prior-1
python stageb.py train --prior work/prior-1 --steps 500 --seed 1 --gpu 0 --out work/ckpt-1
python stageb.py eval  --ckpt work/ckpt-1/step-500.ckpt --seeds 1-32 --gpu 0 --out work/eval-1.json
python stageb.py pilot --runs 3 --steps 500 --datasets 32000 --out results/stageb-pilot

A recipe is data: weights over the regression families of `procgen` and a multiplier on their
length-scale band. Datasets are written in TabICL's saved-prior format (`tabicl.prior._genload`): X
[B, T, H] stored sparse, y [B, T], d, seq_lens, train_sizes. Within each dataset the 80 rows nearest a random
centre come last and are the evaluation rows, so pretraining practises spatial extrapolation, as the
harness is scored. Only the regressor is trained (gaussian and poisson families); binary processes need
the classifier checkpoint and are left out of Stage B.
Training seeds (10,000,000+) are disjoint from every registered case seed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import harness
import procgen

REGRESSION = ("gauss_smooth", "gauss_linear", "gauss_step", "gauss_slx", "poisson_smooth")
RECIPES = {"default": {"weights": {f: 1.0 for f in REGRESSION}, "scale": 1.0}}
H, T, BATCH, HELDOUT = 5, procgen.PROTOCOL["samples"], 64, 80
TRAIN_SEED0 = 10_000_000
ARCH = """--embed_dim 128 --col_num_blocks 3 --col_nhead 8 --col_num_inds 128 --col_affine False
--col_feature_group same --col_feature_group_size 3 --col_target_aware True --col_ssmax True --row_num_blocks 3
--row_nhead 8 --row_num_cls 4 --row_rope_base 100000 --row_rope_interleaved False --icl_num_blocks 12 --icl_nhead 8
--icl_ssmax True --ssmax_type qassmax-mlp-elementwise --ff_factor 2 --norm_first True --zero_init False
--norm_type layernorm_nobias --regression_method quantile --num_quantiles 999""".split()


def checkpoint_path():
  from huggingface_hub import hf_hub_download
  return hf_hub_download("jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt")


def dataset(family, seed, scale):
  """One process as (X [T, H] zero-padded, y [T], d, train_size), evaluation rows last."""
  saved = procgen.BANDS["development"]
  (lo, hi), rest = saved[0], saved[1:]
  procgen.BANDS["training"] = ((lo * scale, hi * scale),) + rest
  try:
    case = procgen.make_case(family, seed, "training")
  finally:
    del procgen.BANDS["training"]
  feats = np.column_stack([case["X"], case["xy"]])
  # evaluation rows: the HELDOUT points nearest a random centre (a contiguous patch); a fixed count, because
  # TabICL's trainer needs the same training size for every dataset in a micro-batch
  centre = procgen.rng_for("heldout", seed).uniform(0, 1, 2)
  test = np.zeros(T, bool)
  test[np.argsort(((case["xy"] - centre) ** 2).sum(1))[:HELDOUT]] = True
  order = np.concatenate([np.flatnonzero(~test), np.flatnonzero(test)])
  X = np.zeros((T, H), np.float32)
  X[:, :feats.shape[1]] = feats[order]
  return X, case["y"][order].astype(np.float32), feats.shape[1], int((~test).sum())


def write_prior(recipe, n, seed, out: Path):
  import torch
  from tabicl.prior._genload import dense2sparse
  out.mkdir(parents=True, exist_ok=False)
  fams = list(recipe["weights"])
  p = np.array([recipe["weights"][f] for f in fams], float)
  rng = procgen.rng_for("prior", seed)
  picks = rng.choice(len(fams), n, p=p / p.sum())
  for b in range(n // BATCH):
    rows = [dataset(fams[picks[b * BATCH + i]], TRAIN_SEED0 + seed * n + b * BATCH + i, recipe["scale"]) for i in range(BATCH)]
    X = torch.tensor(np.stack([r[0] for r in rows]))
    d = torch.tensor([r[2] for r in rows])
    torch.save({"X": dense2sparse(X.view(-1, H), d.repeat_interleave(T)), "y": torch.tensor(np.stack([r[1] for r in rows])),
                "d": d, "seq_lens": torch.full((BATCH,), T), "train_sizes": torch.tensor([r[3] for r in rows]),
                "batch_size": BATCH}, out / f"batch_{b:06d}.pt")
  (out / "recipe.json").write_text(json.dumps({"recipe": recipe, "datasets": n, "seed": seed}))


def train(prior: Path, steps, seed, gpu, out: Path, lr=2e-5, log=None):
  cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1",
         f"--master_port={29500 + int(gpu)}", "-m", "tabicl.train",
         "--wandb_log", "False", "--device", "cuda", "--dtype", "float32", "--np_seed", str(seed), "--torch_seed", str(seed),
         "--max_steps", str(steps), "--batch_size", str(BATCH), "--micro_batch_size", "8", "--lr", str(lr),
         "--muon", "True", "--beta1", "0.9", "--weight_decay", "0.01", "--use_cautious_wd", "False",
         "--scheduler", "cosine_with_restarts", "--warmup_proportion", "0.05", "--cosine_num_cycles", "1",
         "--cosine_amplitude_decay", "1", "--cosine_lr_end", "1e-7", "--gradient_clipping", "1.0",
         "--prior_dir", str(prior), "--batch_size_per_gp", "1", "--min_features", "1", "--max_features", str(H),
         "--min_seq_len", str(T), "--max_seq_len", str(T), "--use_flash_attn3", "False", "--recompute", "False",
         *ARCH, "--checkpoint_dir", str(out), "--checkpoint_path", checkpoint_path(), "--only_load_model", "True",
         "--save_temp_every", str(steps), "--save_perm_every", str(steps)]
  env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
  env.pop("LD_LIBRARY_PATH", None)
  t = time.perf_counter()
  subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
  return time.perf_counter() - t


def evaluate(ckpt, seeds, gpu, partition="selection"):
  """Baseline-harness relative loss with a given checkpoint (None = released weights) on regression families."""
  os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
  from tabicl import TabICLRegressor

  def make(kind):
    return TabICLRegressor(n_estimators=4, device="cuda", random_state=0, **({"model_path": str(ckpt)} if ckpt else {}))
  rows = {}
  for s in seeds:
    for case in procgen.cases(s, partition):
      if case["family"] in REGRESSION:
        rows[f"{case['family']}|{s}"] = harness.score(make, case, harness.BASELINE)
  return rows


def span(text):
  a, _, b = text.partition("-")
  return list(range(int(a), int(b or a) + 1))


def _pilot_run(args):
  i, steps, datasets, out, gpu, seeds = args
  work = Path(out) / f"run-{i}"
  log = open(Path(out) / f"run-{i}.log", "w")
  t = time.perf_counter()
  write_prior(RECIPES["default"], datasets, i, work / "prior")
  gen = time.perf_counter() - t
  secs = train(work / "prior", steps, i, gpu, work / "ckpt", log=log)
  ckpt = sorted((work / "ckpt").glob("*.ckpt"))[-1]
  t = time.perf_counter()
  scores = evaluate(ckpt, seeds, gpu)
  return {"run": i, "gpu": gpu, "prior_seconds": gen, "train_seconds": secs, "eval_seconds": time.perf_counter() - t,
          "checkpoint": ckpt.name, "scores": scores}


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  p = sub.add_parser("pilot")
  p.add_argument("--runs", type=int, default=3)
  p.add_argument("--steps", type=int, default=500)
  p.add_argument("--datasets", type=int, default=32000)
  p.add_argument("--seeds", type=span, default=span("1-32"))
  p.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  import multiprocessing as mp
  args.out.mkdir(parents=True, exist_ok=False)
  jobs = [(i, args.steps, args.datasets, str(args.out), i % 8, args.seeds) for i in range(1, args.runs + 1)]
  with mp.get_context("spawn").Pool(len(jobs) + 1) as pool:
    zero = pool.apply_async(evaluate, (None, args.seeds, len(jobs) % 8))
    runs = pool.map(_pilot_run, jobs)
    zero_shot = zero.get()
  (args.out / "pilot.json").write_text(json.dumps({"zero_shot": zero_shot, "runs": runs, "recipe": RECIPES["default"],
                                                   "steps": args.steps, "datasets": args.datasets}, indent=1))
  base = np.array([zero_shot[k] for k in sorted(zero_shot)])
  for r in runs:
    v = np.array([r["scores"][k] for k in sorted(zero_shot)])
    d = base - v
    print(json.dumps({"run": r["run"], "train_s": round(r["train_seconds"]), "gain_vs_zero_shot": float(d.mean()),
                      "se": float(d.std(ddof=1) / np.sqrt(len(d)))}))


if __name__ == "__main__":
  main()
