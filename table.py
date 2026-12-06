"""Score table: the relative loss of every needed (case, policy) pair, computed once on the GPU host.

python table.py grid  --partitions development,selection --seeds 1-64 --out results/table --gpus 8 --per-gpu 4
python table.py needs --needs results/<run>/audit_needs.json --out results/table --gpus 8 --per-gpu 4

One shard per (partition, seed): `<out>/<partition>/<seed>.json`, a map from "family|policy key" to score.
A shard is written atomically and never overwritten, so an interrupted run resumes where it stopped. The
policy applied to a case is its effective policy (`effective`): the rate target applies to poisson cases only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import harness
import procgen

MODEL = {"name": "TabICLv2", "package": "tabicl==2.2.0", "n_estimators": 4, "random_state": 0,
         "checkpoints": ["tabicl-regressor-v2-20260212.ckpt", "tabicl-classifier-v2-20260212.ckpt"]}


def effective(policy: dict, link: str) -> dict:
  return policy if harness.valid(policy, link) else {**policy, "target": "raw"}


def entry(family: str, policy: dict) -> str:
  return f"{family}|{harness.key_of(effective(policy, procgen.FAMILIES[family][1]))}"


def all_entries(partition: str) -> list[str]:
  families = procgen.SEARCH + (procgen.UNSEEN if partition == "audit" else ())
  return sorted({entry(f, p) for f in families for p in harness.policies()})


def code_hashes() -> dict:
  here = Path(__file__).resolve().parent
  return {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("procgen.py", "harness.py", "table.py")}


def _shard(args):
  out, partition, seed, keys, gpu = args
  path = Path(out) / partition / f"{seed}.json"
  have = json.loads(path.read_text()) if path.exists() else {}
  todo = [k for k in keys if k not in have]
  if not todo:
    return partition, seed, 0, 0.0
  os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
  make = harness.tabicl_maker(n_estimators=MODEL["n_estimators"], device="cuda", seed=MODEL["random_state"])
  by_family = {c["family"]: c for c in procgen.cases(seed, partition)}
  t = time.perf_counter()
  for k in todo:
    family, pkey = k.split("|", 1)
    policy = dict(zip(harness.FIELDS, (type(v)(x) for v, x in zip(harness.BASELINE.values(), pkey.split("|")))))
    have[k] = harness.score(make, by_family[family], policy)
  tmp = path.with_suffix(".tmp")
  tmp.write_text(json.dumps(have, sort_keys=True))
  tmp.replace(path)
  return partition, seed, len(todo), time.perf_counter() - t


def run(jobs, out, gpus, per_gpu, log):
  workers = gpus * per_gpu
  threads = str(max(1, (os.cpu_count() or 8) // workers))  # each torch process would otherwise take every core
  for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = threads
  for p in {j[0] for j in jobs}:
    (Path(out) / p).mkdir(parents=True, exist_ok=True)
  meta = Path(out) / "meta.json"
  info = {"model": MODEL, "code_sha256": code_hashes(), "protocol": procgen.PROTOCOL}
  if meta.exists() and json.loads(meta.read_text()) != info:
    raise SystemExit("table was built with other code or settings; use a new --out")
  meta.write_text(json.dumps(info, indent=2))
  tasks = [(str(out), p, s, keys, i % gpus) for i, (p, s, keys) in enumerate(jobs)]
  done, t0 = 0, time.perf_counter()
  with mp.get_context("spawn").Pool(workers, maxtasksperchild=8) as pool:
    for partition, seed, n, secs in pool.imap_unordered(_shard, tasks):
      done += 1
      print(json.dumps({"partition": partition, "seed": seed, "scored": n, "seconds": round(secs, 1),
                        "done": done, "of": len(tasks), "elapsed_s": round(time.perf_counter() - t0)}), file=log, flush=True)


def span(text):
  out = []
  for part in text.split(","):
    a, _, b = part.partition("-")
    out += list(range(int(a), int(b or a) + 1))
  return out


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  g = sub.add_parser("grid")
  g.add_argument("--partitions", default="development,selection")
  g.add_argument("--seeds", type=span, required=True)
  n = sub.add_parser("needs")
  n.add_argument("--needs", type=Path, required=True)
  for p in (g, n):
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--per-gpu", type=int, default=4)
  args = ap.parse_args()
  if args.cmd == "grid":
    jobs = [(p, s, all_entries(p)) for s in args.seeds for p in args.partitions.split(",")]
  else:
    needs = json.loads(args.needs.read_text())  # {"audit": {"seed": [entries]}}
    jobs = [(p, int(s), sorted(keys)) for p, by_seed in needs.items() for s, keys in by_seed.items()]
  run(jobs, args.out, args.gpus, args.per_gpu, log=open(Path(args.out).with_suffix(".log"), "a"))


if __name__ == "__main__":
  main()
