"""Campaigns, fixed update, reliability check and paired gates, over a precomputed score table.

python rsi.py g0 --table results/table --grid-seeds 1-32 --floor-seeds 1-32 --output results/g0
python rsi.py needs --table results/table --calibration-seeds A-B --evaluation-seeds C-D --output results/needs.json
python rsi.py experiment --table results/table --calibration-seeds A-B --evaluation-seeds C-D --output results/exp
python rsi.py verify results/exp

The design follows spatial-stats-lab (`sslab.py`), the one earlier experiment here that passed its meta
gate: development loss screens a change, selection accepts or rejects it, the audit is scored once after
freezing and is never returned to the improver or to the update. Needs only NumPy; TabICLv2 is not called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

import harness
import procgen
from table import entry

PROTOCOL = {"version": 1, "proposals": 5, "max_family_regression": 0.25, "minimum_gain": 1e-6,
            "g0_min_headroom": 0.05, "g0_min_left": 1 / 3, "effect_share": 0.1, "reliability_rho": 0.5}
MUTATIONS = tuple((f, v) for f, values in harness.FIELDS.items() for v in values)
BASELINE = harness.BASELINE
TABLE: Path | None = None


def digest(value) -> str:
  return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=None)
def shard(partition: str, seed: int) -> dict:
  path = TABLE / partition / f"{seed}.json"
  if not path.exists():
    raise KeyError(f"missing table shard {partition}/{seed}")
  return json.loads(path.read_text())


def families(partition: str):
  return procgen.SEARCH + (procgen.UNSEEN if partition == "audit" else ())


def evaluate(partition: str, seed: int, policy: dict) -> dict:
  table = shard(partition, seed)
  rows = {}
  for f in families(partition):
    k = entry(f, policy)
    if k not in table:
      raise KeyError(f"table has no score for {partition}/{seed}/{k}")
    rows[f] = table[k]
  return {"mean_loss": float(np.mean(list(rows.values()))), "family_loss": rows}


def acceptable(candidate, champion, baseline):
  limit = PROTOCOL["max_family_regression"]
  regressed = [f for f, v in candidate["family_loss"].items() if v > baseline["family_loss"][f] * (1 + limit)]
  return candidate["mean_loss"] < champion["mean_loss"] - PROTOCOL["minimum_gain"] and not regressed


def order_v0(seed):
  """Frozen improver: a seeded shuffle of every single-field change."""
  order = list(MUTATIONS)
  procgen.rng_for("improver-v0", seed).shuffle(order)
  return [list(m) for m in order]


def order_v1(seed, memory):
  """Updated improver: the memory's ranked changes first, then the rest in the frozen order."""
  ranked = [list(m) for m in memory["order"]]
  return ranked + [m for m in order_v0(seed) if m not in ranked]


def campaign(seed, order, *, audit=True, blind=False):
  dev0, sel0 = evaluate("development", seed, BASELINE), evaluate("selection", seed, BASELINE)
  flags = []
  if blind:  # no-feedback control: accept decisions replayed from a permutation of the real outcomes
    flags = [r["accepted"] for r in campaign(seed, order, audit=False)["history"]]
    procgen.rng_for("control", seed).shuffle(flags)
  champion, cdev, csel, history = dict(BASELINE), dev0, sel0, []
  for field, value in order:
    if len(history) == PROTOCOL["proposals"]:
      break
    if champion[field] == value:
      continue
    policy = {**champion, field: value}
    dev = evaluate("development", seed, policy)
    row = {"change": [field, value], "policy": policy, "development_loss": dev["mean_loss"],
           "development_gain": cdev["mean_loss"] - dev["mean_loss"]}
    if blind:
      row["screened"], row["accepted"] = True, len(history) < len(flags) and flags[len(history)]
      sel = evaluate("selection", seed, policy) if row["accepted"] else None
    else:
      row["screened"] = dev["mean_loss"] < cdev["mean_loss"] - PROTOCOL["minimum_gain"]
      sel = evaluate("selection", seed, policy) if row["screened"] else None
      row["accepted"] = bool(sel) and acceptable(sel, csel, sel0)
    if row["accepted"] and sel is not None:
      champion, cdev, csel = policy, dev, sel
    history.append(row)
  result = {"seed": seed, "history": history, "champion": champion,
            "baseline_selection": sel0["mean_loss"], "champion_selection": csel["mean_loss"]}
  if audit:  # after freezing
    base, win = evaluate("audit", seed, BASELINE), evaluate("audit", seed, champion)
    result["audit"] = {"baseline": base["mean_loss"], "winner": win["mean_loss"],
                       "family_baseline": base["family_loss"], "family_winner": win["family_loss"]}
  return result


def learn(calibration):
  """Fixed update: rank single-field changes by mean development gain (no work denominator; lab lesson)."""
  gains = {}
  for run in calibration:
    for row in run["history"]:
      gains.setdefault(tuple(row["change"]), []).append(row["development_gain"])
  scores = {m: float(np.mean(g)) for m, g in gains.items()}
  order = sorted(scores, key=lambda m: (-scores[m], MUTATIONS.index(m)))
  return {"version": 1, "kind": "mean development gain per single-field change",
          "order": [list(m) for m in order if scores[m] > 0],
          "scores": [[list(m), scores[m], len(gains[m])] for m in order]}


def spearman(a, b):
  rank = lambda v: np.argsort(np.argsort(v)).astype(float)
  ra, rb = rank(np.asarray(a)), rank(np.asarray(b))
  return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() and rb.std() else 0.0


def reliability(calibration):
  """Leave-one-seed-out rank agreement of the memory's scores; three-valued."""
  rhos = []
  for held in calibration:
    rest = learn([r for r in calibration if r is not held])
    known = {tuple(m): s for m, s, _ in rest["scores"]}
    pairs = [(row["development_gain"], known[tuple(row["change"])]) for row in held["history"]
             if tuple(row["change"]) in known]
    if len(pairs) >= 4:
      rhos.append(spearman(*zip(*pairs)))
  if len(rhos) < 3:
    return {"verdict": "insufficient", "rho": None, "seeds": len(rhos)}
  rho = float(np.mean(rhos))
  return {"verdict": "reliable" if rho >= PROTOCOL["reliability_rho"] else "unreliable", "rho": rho, "seeds": len(rhos)}


def paired(a, b):
  d = np.asarray(a) - np.asarray(b)
  return {"mean": float(d.mean()), "se": float(d.std(ddof=1) / math.sqrt(len(d))), "wins": int((d > 1e-9).sum()),
          "losses": int((d < -1e-9).sum()), "n": len(d)}


def arms(calibration_seeds):
  calibration = [campaign(s, order_v0(s), audit=False) for s in calibration_seeds]
  memory = learn(calibration)
  shuffled = [m for m, _, _ in memory["scores"]]
  procgen.rng_for("memory-control").shuffle(shuffled)
  control = {"order": shuffled[:len(memory["order"])]}
  return calibration, memory, control


def run_arm(name, seed, memory, control, audit):
  if name == "v0":
    return campaign(seed, order_v0(seed), audit=audit)
  if name == "blind":
    return campaign(seed, order_v0(seed), audit=audit, blind=True)
  if name == "v1":
    return campaign(seed, order_v1(seed, memory), audit=audit)
  if name == "v1_permuted":
    return campaign(seed, order_v1(seed, control), audit=audit)
  raise ValueError(name)


ARMS = ("v0", "blind", "v1", "v1_permuted")


def g0(grid_seeds, floor_seeds):
  """Ceiling and noise floor on development and selection only; the audit is not touched."""
  pols = harness.policies()
  dev = np.array([[evaluate("development", s, p)["mean_loss"] for p in pols] for s in grid_seeds])
  sel = np.array([[evaluate("selection", s, p)["mean_loss"] for p in pols] for s in grid_seeds])
  base = pols.index(BASELINE)
  fixed, hindsight = int(dev.mean(0).argmin()), int(sel.mean(0).argmin())
  floor = [campaign(s, order_v0(s), audit=False) for s in floor_seeds]
  champion = np.array([r["champion_selection"] for r in floor])
  baseline = np.array([r["baseline_selection"] for r in floor])
  headroom = float(sel[:, base].mean() - sel.min(1).mean())
  captured = float((baseline - champion).mean())
  share = headroom / float(sel[:, base].mean())
  left = 1 - captured / headroom if headroom > 0 else 0.0
  delta = PROTOCOL["effect_share"] * headroom
  sd = float(champion.std(ddof=1))
  seeds = min(512, max(32, math.ceil((2.8 * sd * math.sqrt(2) / delta) ** 2))) if delta > 0 else None
  by_value = {f: {str(v): float(np.mean([sel[:, i].mean() for i, p in enumerate(pols) if p[f] == v])) for v in vals}
              for f, vals in harness.FIELDS.items()}
  return {"grid_seeds": list(grid_seeds), "floor_seeds": list(floor_seeds),
          "selection": {"baseline": float(sel[:, base].mean()), "oracle": 1.0,
                        "best_fixed_chosen_on_development": float(sel[:, fixed].mean()), "best_fixed_policy": pols[fixed],
                        "best_single_in_hindsight": float(sel[:, hindsight].mean()), "hindsight_policy": pols[hindsight],
                        "per_seed_best": float(sel.min(1).mean())},
          "development_selection_rank_agreement": float(np.mean([spearman(dev[i], sel[i]) for i in range(len(grid_seeds))])),
          "mean_selection_loss_by_value": by_value,
          "headroom": headroom, "headroom_share_of_baseline": share,
          "v0": {"mean_selection_gain": captured, "share_of_headroom_left": left, "champion_selection_sd": sd,
                 "campaigns_with_no_accept": int(sum(r["champion"] == BASELINE for r in floor))},
          "smallest_effect_of_interest": delta, "seeds_for_g2": seeds,
          "passes": bool(share >= PROTOCOL["g0_min_headroom"] and left >= PROTOCOL["g0_min_left"])}


def audit_needs(calibration_seeds, evaluation_seeds):
  """Audit entries the experiment will read: baseline and each arm's frozen champion per evaluation seed."""
  _, memory, control = arms(calibration_seeds)
  needs = {}
  for s in evaluation_seeds:
    champs = [BASELINE] + [run_arm(a, s, memory, control, audit=False)["champion"] for a in ARMS]
    needs[str(s)] = sorted({entry(f, c) for c in champs for f in families("audit")})
  return {"audit": needs}


def experiment(calibration_seeds, evaluation_seeds):
  calibration, memory, control = arms(calibration_seeds)
  runs = {a: [run_arm(a, s, memory, control, audit=True) for s in evaluation_seeds] for a in ARMS}
  loss = {a: [r["audit"]["winner"] for r in rows] for a, rows in runs.items()}
  baseline = [r["audit"]["baseline"] for r in runs["v0"]]
  check = reliability(calibration)
  g1_gain, g1_control = paired(baseline, loss["v0"]), paired(loss["blind"], loss["v0"])
  g2, g2_control = paired(loss["v0"], loss["v1"]), paired(loss["v1_permuted"], loss["v1"])
  over = lambda p: p["mean"] > 2 * p["se"]
  room = float(np.mean(baseline)) - 1.0
  fams = families("audit")
  summary = {
    "mean_audit_loss": {"baseline": float(np.mean(baseline)), "oracle": 1.0, **{k: float(np.mean(v)) for k, v in loss.items()}},
    "share_of_possible_gain": {k: (float(np.mean(baseline)) - float(np.mean(v))) / room for k, v in loss.items()},
    "v0_minus_baseline_gain": g1_gain, "v0_over_blind_control": g1_control,
    "v1_over_v0": g2, "v1_over_permuted_memory": g2_control, "reliability": check,
    "G1": bool(over(g1_gain) and over(g1_control)),
    "G2": bool(over(g2) and over(g2_control) and check["verdict"] == "reliable"),
    "selection_gain": {k: float(np.mean([r["baseline_selection"] - r["champion_selection"] for r in rows])) for k, rows in runs.items()},
    "accepted_per_campaign": {k: float(np.mean([sum(h["accepted"] for h in r["history"]) for r in rows])) for k, rows in runs.items()},
    "family_audit_gain": {k: {f: float(np.mean([r["audit"]["family_baseline"][f] - r["audit"]["family_winner"][f] for r in rows]))
                              for f in fams} for k, rows in runs.items()},
    "unseen_family_gain": {k: float(np.mean([np.mean([r["audit"]["family_baseline"][f] - r["audit"]["family_winner"][f]
                                                      for f in procgen.UNSEEN]) for r in rows])) for k, rows in runs.items()},
  }
  here = Path(__file__).resolve().parent
  return {"format_version": 1, "protocol": PROTOCOL, "protocol_sha256": digest(PROTOCOL),
          "code_sha256": {n: hashlib.sha256((here / n).read_bytes()).hexdigest() for n in ("rsi.py", "procgen.py", "harness.py", "table.py")},
          "table_meta": json.loads((TABLE / "meta.json").read_text()),
          "calibration_seeds": list(calibration_seeds), "evaluation_seeds": list(evaluation_seeds),
          "calibration": calibration, "memory": memory, "control_memory": control, "runs": runs, "summary": summary}


def ledger(result):
  rows, previous = [], "0" * 64
  for phase, runs in [("calibration", result["calibration"])] + sorted(result["runs"].items()):
    for run in runs:
      for attempt, item in enumerate(run["history"]):
        item = {"phase": phase, "seed": run["seed"], "attempt": attempt, "previous_sha256": previous, **item}
        previous = digest(item)
        rows.append({**item, "sha256": previous})
  return rows


def span(text):
  a, _, b = text.partition("-")
  return list(range(int(a), int(b or a) + 1))


def main(argv=None):
  global TABLE
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  g = sub.add_parser("g0")
  g.add_argument("--grid-seeds", type=span, required=True)
  g.add_argument("--floor-seeds", type=span, required=True)
  for name in ("needs", "experiment"):
    c = sub.add_parser(name)
    c.add_argument("--calibration-seeds", type=span, required=True)
    c.add_argument("--evaluation-seeds", type=span, required=True)
  for c in (g, sub.choices["needs"], sub.choices["experiment"]):
    c.add_argument("--table", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True, help="new path; never overwritten")
  v = sub.add_parser("verify")
  v.add_argument("directory", type=Path)
  v.add_argument("--table", type=Path, required=True)
  args = ap.parse_args(argv)
  TABLE = args.table
  try:
    if args.cmd == "verify":
      saved = json.loads((args.directory / "experiment.json").read_text())
      rows = [json.loads(line) for line in (args.directory / "ledger.jsonl").read_text().splitlines()]
      if rows != ledger(saved):
        raise ValueError("ledger does not match the experiment")
      fresh = experiment(saved["calibration_seeds"], saved["evaluation_seeds"])
      if json.loads(json.dumps(fresh)) != saved:
        raise ValueError("experiment replay mismatch (code, table or protocol changed)")
      print("Verified: experiment replays from the table and the ledger chain matches. Hashes are not signatures.")
      return 0
    if args.output.exists():
      raise ValueError("output exists; choose a new path")
    if args.cmd == "g0":
      result = g0(args.grid_seeds, args.floor_seeds)
      args.output.mkdir(parents=True)
      (args.output / "g0.json").write_text(json.dumps(result, indent=2) + "\n")
      print(json.dumps({k: v for k, v in result.items() if k != "mean_selection_loss_by_value"}, indent=2))
    elif args.cmd == "needs":
      args.output.parent.mkdir(parents=True, exist_ok=True)
      args.output.write_text(json.dumps(audit_needs(args.calibration_seeds, args.evaluation_seeds)) + "\n")
    else:
      result = experiment(args.calibration_seeds, args.evaluation_seeds)
      args.output.mkdir(parents=True)
      (args.output / "experiment.json").write_text(json.dumps(result) + "\n")
      (args.output / "summary.json").write_text(json.dumps(result["summary"], indent=2) + "\n")
      (args.output / "ledger.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in ledger(result)))
      print(json.dumps(result["summary"], indent=2))
    return 0
  except (ValueError, OSError, KeyError) as error:
    print(f"error: {error}", file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(main())
