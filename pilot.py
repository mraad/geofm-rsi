"""Cost and determinism pilot on throwaway seeds (9001+), never used by any gate.

python pilot.py --gpus 8 --per-gpu 1,4,8 --out results/pilot
Measures: seconds per (case, policy) at several processes per GPU, and whether a repeated score is identical.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import harness
import procgen

SEEDS = range(9001, 9100)


def cap_threads(workers):
  """One torch process per worker would each take every core; cap threads so workers do not compete."""
  n = str(max(1, (os.cpu_count() or 8) // workers))
  for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = n


def _work(args):
  gpu, jobs = args
  os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
  make = harness.tabicl_maker(device="cuda")
  out = []
  for seed, family, pkey in jobs:
    case = procgen.make_case(family, seed, "development")
    policy = next(p for p in harness.policies(case["link"]) if harness.key_of(p) == pkey)
    t = time.perf_counter()
    s = harness.score(make, case, policy)
    out.append({"seed": seed, "family": family, "policy": pkey, "score": s, "seconds": time.perf_counter() - t})
  return out


def jobs_for(n):
  out, i = [], 0
  for seed in SEEDS:
    for family in procgen.SEARCH:
      link = procgen.FAMILIES[family][1]
      for p in harness.policies(link)[::9]:
        out.append((seed, family, harness.key_of(p)))
        i += 1
        if i == n:
          return out
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--gpus", type=int, default=8)
  ap.add_argument("--per-gpu", default="1,4,8")
  ap.add_argument("--jobs-per-worker", type=int, default=12)
  ap.add_argument("--out", type=Path, required=True)
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  report = {"concurrency": []}
  for k in map(int, args.per_gpu.split(",")):
    workers = args.gpus * k
    cap_threads(workers)
    jobs = jobs_for(workers * args.jobs_per_worker)
    chunks = [(w % args.gpus, jobs[w::workers]) for w in range(workers)]
    t = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
      rows = [r for part in pool.map(_work, chunks) for r in part]
    wall = time.perf_counter() - t
    report["concurrency"].append({"per_gpu": k, "workers": workers, "evaluations": len(rows), "wall_s": wall,
                                  "evaluations_per_s": len(rows) / wall,
                                  "mean_s_per_evaluation_in_worker": sum(r["seconds"] for r in rows) / len(rows)})
    print(json.dumps(report["concurrency"][-1]), flush=True)
    (args.out / f"rows_{k}.json").write_text(json.dumps(rows))
  first = json.loads((args.out / f"rows_{args.per_gpu.split(',')[0]}.json").read_text())
  again = {(r["seed"], r["family"], r["policy"]): r["score"] for r in _work((0, [(r["seed"], r["family"], r["policy"]) for r in first[:6]]))}
  report["determinism"] = [{"key": list(k), "first": next(r["score"] for r in first if (r["seed"], r["family"], r["policy"]) == k),
                            "again": v} for k, v in again.items()]
  report["identical"] = all(d["first"] == d["again"] for d in report["determinism"])
  (args.out / "pilot.json").write_text(json.dumps(report, indent=2))
  print(json.dumps({"identical": report["identical"]}))


if __name__ == "__main__":
  main()
