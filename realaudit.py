"""Real-data audit of frozen harness policies (after freezing; never shown to an improver).

python realaudit.py --policies results/<run>/real_policies.json --geofm ../geo-fm --cache data/cache --out results/real

Two sets, both from the public geo-fm repository:
- external: four datasets on contiguous south / middle / north regions (`results/contiguous-tabdpt/cases`),
  with saved arcpy GWR predictions on the same rows (ArcGIS Pro 3.8.1). Metric: MAE (continuous), log loss (binary).
- real: the seven `geofm.data.real` sets with 5-seed spatial block folds, as in geo-fm.
  Metric: RMSE (continuous), log loss (binary), Poisson deviance (count).
Coordinates are rescaled to the unit square per axis, because the harness quadrants and rotated axes assume it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import harness
import procgen
import table

LINK = {"continuous": "gaussian", "binary": "binary", "count": "poisson"}


def unit(xy):
  lo, hi = xy.min(0), xy.max(0)
  return (xy - lo) / np.where(hi > lo, hi - lo, 1.0)


def case_of(name, xy, X, y, task, names, fold):
  names = list(names)
  if task == "count":  # the Tokyo set carries log expected deaths as a covariate; the rate target uses it
    names[names.index("log_expected")] = "log_exposure"
  return {"key": name, "family": name, "link": LINK[task], "xy": unit(np.asarray(xy, float)), "X": np.asarray(X, float),
          "names": names, "y": np.asarray(y, float), "fold": np.asarray(fold, int)}


def metric(case, pred, kind):
  y = case["y"]
  if case["link"] == "binary":
    return procgen.loss("binary", y, pred)
  if case["link"] == "poisson":
    return procgen.loss("poisson", y, pred)
  return float(np.mean(np.abs(y - pred))) if kind == "mae" else float(np.sqrt(np.mean((y - pred) ** 2)))


def oof(make, case, policy):
  pred = np.zeros(len(case["y"]))
  for f in np.unique(case["fold"]):
    te, tr = np.flatnonzero(case["fold"] == f), np.flatnonzero(case["fold"] != f)
    pred[te] = harness.predict_fold(make, case, policy, tr, te)
  return pred


def external_cases(geofm: Path):
  import pandas as pd
  root = geofm / "results/contiguous-tabdpt"
  for path in sorted((root / "cases").glob("*.csv")):
    name = path.stem.removesuffix("_s0")
    g = pd.read_csv(path)
    feats = [c for c in g.columns if c.startswith("X")]
    task = g.task.iloc[0]
    case = case_of(name, g[["x", "y"]].to_numpy(), g[feats].to_numpy(), g.target.to_numpy(), task, feats, g.fold.to_numpy())
    arc = pd.read_csv(root / "arcpy" / f"gwr_{name}" / "predictions.csv").set_index("row").loc[g.row]
    gwr = arc.prob_1.to_numpy(float) if task == "binary" else arc.predicted.to_numpy(float)
    yield case, gwr, g.fold.to_numpy()


def real_cases(geofm: Path, cache: Path, seeds):
  sys.path.insert(0, str(geofm))
  from geofm import data
  for name, task in data.REAL.items():
    xy, X, y, task, feats = data.real(name, cache=str(cache))
    for s in seeds:
      yield case_of(f"{name}/s{s}", xy, X, y, task, feats, data.block_folds(np.asarray(xy, float), 5, s)), s


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--policies", type=Path, required=True, help="JSON list of policies; the baseline is always added")
  ap.add_argument("--geofm", type=Path, required=True)
  ap.add_argument("--cache", type=Path, required=True)
  ap.add_argument("--seeds", default="0,1,2,3,4")
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--gpu", default="0")
  args = ap.parse_args()
  args.out.mkdir(parents=True, exist_ok=False)
  os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
  pols = [harness.BASELINE] + [p for p in json.loads(args.policies.read_text()) if p != harness.BASELINE]
  make = harness.tabicl_maker(n_estimators=table.MODEL["n_estimators"], device="cuda", seed=table.MODEL["random_state"])
  rows = []
  log = open(args.out / "run.log", "w")
  for case, gwr, fold in external_cases(args.geofm):
    regions = {"pooled": np.ones(len(fold), bool), **{r: fold == i for i, r in enumerate(("south", "middle", "north"))}}
    for region, m in regions.items():
      sub = {**case, "y": case["y"][m]}
      rows.append({"set": "external", "dataset": case["key"], "region": region, "policy": "arcpy_gwr",
                   "loss": metric(sub, np.clip(gwr[m], 1e-6, None) if case["link"] != "gaussian" else gwr[m], "mae")})
    for p in pols:
      t = time.perf_counter()
      pred = oof(make, case, table.effective(p, case["link"]))
      for region, m in regions.items():
        rows.append({"set": "external", "dataset": case["key"], "region": region, "policy": harness.key_of(p),
                     "loss": metric({**case, "y": case["y"][m]}, pred[m], "mae")})
      print(json.dumps({"dataset": case["key"], "policy": harness.key_of(p), "s": round(time.perf_counter() - t, 1)}), file=log, flush=True)
  for case, s in real_cases(args.geofm, args.cache, [int(x) for x in args.seeds.split(",")]):
    for p in pols:
      t = time.perf_counter()
      pred = oof(make, case, table.effective(p, case["link"]))
      rows.append({"set": "real", "dataset": case["key"].split("/")[0], "seed": s, "policy": harness.key_of(p),
                   "loss": metric(case, pred, "rmse")})
      print(json.dumps({"dataset": case["key"], "policy": harness.key_of(p), "s": round(time.perf_counter() - t, 1)}), file=log, flush=True)
  (args.out / "scores.json").write_text(json.dumps({"policies": pols, "model": table.MODEL,
                                                     "code_sha256": table.code_hashes(), "rows": rows}, indent=1))


if __name__ == "__main__":
  main()
