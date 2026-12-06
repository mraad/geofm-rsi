import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import harness  # noqa: E402
import procgen  # noqa: E402


class ProcgenTest(unittest.TestCase):
  def test_oracle_is_one_and_deterministic(self):
    for case in procgen.cases(7, "audit"):
      self.assertAlmostEqual(procgen.relative_loss(case, case["mu"]), 1.0)
      again = procgen.make_case(case["family"], 7, "audit")
      np.testing.assert_array_equal(case["y"], again["y"])

  def test_losses_match_closed_forms(self):
    y = np.array([0.0, 1.0, 3.0])
    self.assertAlmostEqual(procgen.loss("gaussian", y, np.array([1.0, 1.0, 1.0])), (1 + 0 + 4) / 3)
    self.assertAlmostEqual(procgen.loss("binary", np.array([1.0, 0.0]), np.array([0.5, 0.5])), np.log(2))
    # Poisson deviance of y = mu is zero; of y = 0 is 2 mu
    self.assertAlmostEqual(procgen.loss("poisson", y, y + 0.0), 0.0, places=5)
    self.assertAlmostEqual(procgen.loss("poisson", np.zeros(1), np.array([2.0])), 4.0)

  def test_folds_and_partitions(self):
    dev, audit = procgen.cases(1, "development"), procgen.cases(1, "audit")
    self.assertEqual(len(dev), len(procgen.SEARCH))
    self.assertEqual(len(audit), len(procgen.SEARCH) + len(procgen.UNSEEN))
    for case in dev + audit:
      self.assertEqual(len(np.unique(case["fold"])), procgen.PROTOCOL["folds"])
    bands = [procgen.BANDS[p][0] for p in procgen.PARTITIONS]
    for i in range(3):
      for j in range(i + 1, 3):
        a, b = bands[i], bands[j]
        self.assertTrue(a[1] <= b[0] or b[1] <= a[0], "length-scale bands overlap")

  def test_a_better_mean_scores_better(self):
    case = procgen.make_case("gauss_smooth", 3, "development")
    noisy = case["mu"] + 0.5
    self.assertGreater(procgen.relative_loss(case, noisy), 1.0)


class HarnessTest(unittest.TestCase):
  def test_policy_counts(self):
    self.assertEqual(len(harness.policies("gaussian")), 54)
    self.assertEqual(len(harness.policies("poisson")), 108)
    self.assertIn(harness.BASELINE, harness.policies("binary"))

  def test_every_policy_scores_on_every_link(self):
    for family in ("gauss_slx", "binary_smooth", "poisson_step"):
      case = procgen.make_case(family, 2, "audit")
      for policy in harness.policies(case["link"])[::7]:
        s = harness.score(harness.linear_maker, case, policy)
        self.assertTrue(0.5 < s <= procgen.PROTOCOL["loss_cap"], (family, policy, s))

  def test_lagx_helps_linear_model_on_slx(self):
    case = procgen.make_case("gauss_slx", 4, "development")
    base = harness.score(harness.linear_maker, case, harness.BASELINE)
    lagx = harness.score(harness.linear_maker, case, {**harness.BASELINE, "neighbours": "lagx"})
    self.assertLess(lagx, base)

  def test_rate_target_gives_finite_scores(self):
    case = procgen.make_case("poisson_smooth", 5, "development")
    raw = harness.score(harness.linear_maker, case, harness.BASELINE)
    rate = harness.score(harness.linear_maker, case, {**harness.BASELINE, "target": "rate"})
    self.assertTrue(np.isfinite(raw) and np.isfinite(rate))

  def test_no_leakage_from_test_fold(self):
    case = dict(procgen.make_case("gauss_step", 6, "development"))
    te = np.flatnonzero(case["fold"] == 0)
    tr = np.flatnonzero(case["fold"] != 0)
    for policy in ({**harness.BASELINE, "neighbours": "lagy", "blend": 0.9}, {**harness.BASELINE, "context": "local"}):
      a = harness.predict_fold(harness.linear_maker, case, policy, tr, te)
      changed = dict(case, y=case["y"].copy())
      changed["y"][te] += 100.0
      b = harness.predict_fold(harness.linear_maker, changed, policy, tr, te)
      np.testing.assert_allclose(a, b)

  def test_invalid_policy_is_rejected(self):
    case = procgen.make_case("gauss_smooth", 1, "development")
    with self.assertRaises(ValueError):
      harness.score(harness.linear_maker, case, {**harness.BASELINE, "target": "rate"})


if __name__ == "__main__":
  unittest.main()
