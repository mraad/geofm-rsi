import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import harness  # noqa: E402
import procgen  # noqa: E402
import rsi  # noqa: E402
import table  # noqa: E402


def build(root: Path, partition: str, seed: int, keys):
  """A table shard scored with the linear stand-in model (no GPU)."""
  path = root / partition / f"{seed}.json"
  path.parent.mkdir(parents=True, exist_ok=True)
  have = json.loads(path.read_text()) if path.exists() else {}
  cases = {c["family"]: c for c in procgen.cases(seed, partition)}
  for k in keys:
    family, pkey = k.split("|", 1)
    policy = dict(zip(harness.FIELDS, (type(v)(x) for v, x in zip(harness.BASELINE.values(), pkey.split("|")))))
    have[k] = harness.score(harness.linear_maker, cases[family], policy)
  path.write_text(json.dumps(have))


class RsiTest(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.tmp = tempfile.TemporaryDirectory()
    cls.root = Path(cls.tmp.name) / "table"
    for s in range(1, 7):
      for p in ("development", "selection"):
        build(cls.root, p, s, table.all_entries(p))
    (cls.root / "meta.json").write_text(json.dumps({"model": "linear stand-in"}))

  @classmethod
  def tearDownClass(cls):
    cls.tmp.cleanup()

  def test_policy_round_trip_through_keys(self):
    for p in harness.policies():
      k = table.entry("poisson_smooth", p).split("|", 1)[1]
      back = dict(zip(harness.FIELDS, (type(v)(x) for v, x in zip(harness.BASELINE.values(), k.split("|")))))
      self.assertEqual(back, p)

  def test_needs_experiment_verify(self):
    out = Path(self.tmp.name)
    self.assertEqual(rsi.main(["needs", "--table", str(self.root), "--calibration-seeds", "1-3",
                               "--evaluation-seeds", "4-6", "--output", str(out / "needs.json")]), 0)
    needs = json.loads((out / "needs.json").read_text())
    for s, keys in needs["audit"].items():
      build(self.root, "audit", int(s), keys)
    rsi.shard.cache_clear()
    self.assertEqual(rsi.main(["experiment", "--table", str(self.root), "--calibration-seeds", "1-3",
                               "--evaluation-seeds", "4-6", "--output", str(out / "exp")]), 0)
    summary = json.loads((out / "exp" / "summary.json").read_text())
    self.assertIn("G2", summary)
    self.assertEqual(rsi.main(["verify", str(out / "exp"), "--table", str(self.root)]), 0)
    # the audit never reaches the improver: champions are identical without audit scores
    saved = json.loads((out / "exp" / "experiment.json").read_text())
    for run in saved["runs"]["v0"]:
      again = rsi.campaign(run["seed"], rsi.order_v0(run["seed"]), audit=False)
      self.assertEqual(again["champion"], run["champion"])

  def test_g0_runs(self):
    rsi.TABLE = self.root
    result = rsi.g0(range(1, 7), range(1, 7))
    self.assertGreaterEqual(result["headroom"], 0.0)
    self.assertIn("seeds_for_g2", result)


if __name__ == "__main__":
  unittest.main()
