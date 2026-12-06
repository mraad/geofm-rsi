"""Harness policies around a frozen tabular model, and their out-of-fold score on one case.

A policy is data, not code: a record of five fields. The model is never trained on the case beyond what an
in-context model does with its context rows. Every row is predicted once, from a model whose context holds
only rows of the other folds.
"""

from __future__ import annotations

import itertools

import numpy as np

import procgen

FIELDS = {
  "context": ("global", "local"),          # one model, or one model per quadrant on nearby rows
  "coords": ("xy", "xy_rot", "none"),      # coordinates as columns; plus 45-degree rotated axes; or none
  "neighbours": ("none", "lagx", "lagy"),  # mean covariates of 8 nearest rows; mean target of 8 nearest training rows
  "blend": (0.0, 0.5, 0.9),                # share of a 16-nearest-neighbour local estimate in the final prediction
  "target": ("raw", "rate"),               # rate = y / exposure, poisson only
}
BASELINE = {"context": "global", "coords": "xy", "neighbours": "none", "blend": 0.0, "target": "raw"}
K_LAG, K_BLEND, MARGIN = 8, 16, 0.15


def valid(policy: dict, link: str) -> bool:
  return policy["target"] == "raw" or link == "poisson"


def policies(link: str | None = None) -> list[dict]:
  """Every policy, or every policy valid for one link, in a fixed order."""
  out = [dict(zip(FIELDS, values)) for values in itertools.product(*FIELDS.values())]
  return [p for p in out if link is None or valid(p, link)]


def key_of(policy: dict) -> str:
  return "|".join(str(policy[f]) for f in FIELDS)


def _knn(train_xy, query_xy, k, exclude_self=False):
  d = ((query_xy[:, None, :] - train_xy[None]) ** 2).sum(-1)
  if exclude_self:
    np.fill_diagonal(d, np.inf)
  return np.argsort(d, axis=1)[:, :k]


def features(case, policy, tr, rows):
  """Feature matrix for `rows`. Target-derived columns use training rows only (no leakage from the fold)."""
  xy, X = case["xy"], case["X"]
  cols = [X[rows]]
  if policy["coords"] in ("xy", "xy_rot"):
    cols.append(xy[rows])
  if policy["coords"] == "xy_rot":
    cols.append(np.column_stack([xy[rows].sum(1), xy[rows, 0] - xy[rows, 1]]) / np.sqrt(2))
  if policy["neighbours"] == "lagx":  # covariates are known at every location, so all rows may be used
    idx = _knn(xy, xy[rows], K_LAG + 1)[:, 1:]
    cols.append(X[idx].mean(1))
  if policy["neighbours"] == "lagy":
    same = np.array_equal(rows, tr)
    idx = _knn(xy[tr], xy[rows], K_LAG, exclude_self=same)
    cols.append(_target(case, policy, tr)[idx].mean(1)[:, None])
  return np.column_stack(cols)


def _exposure(case):
  return np.exp(case["X"][:, case["names"].index("log_exposure")])


def _target(case, policy, rows):
  y = case["y"][rows]
  return y / _exposure(case)[rows] if policy["target"] == "rate" else y


def _fit_predict(make, case, policy, tr, te):
  link = case["link"]
  model = make("classification" if link == "binary" else "regression")
  if link == "binary" and len(np.unique(case["y"][tr])) < 2:
    return np.full(len(te), case["y"][tr].mean())
  model.fit(features(case, policy, tr, tr), _target(case, policy, tr))
  Xte = features(case, policy, tr, te)
  if link == "binary":
    return model.predict_proba(Xte)[:, 1]
  pred = model.predict(Xte)
  if link == "poisson":
    pred = np.maximum(pred, 1e-6)
    if policy["target"] == "rate":
      pred = pred * _exposure(case)[te]
  return pred


def predict_fold(make, case, policy, tr, te):
  """Predictions for test rows `te` from training rows `tr`."""
  if policy["context"] == "global":
    pred = _fit_predict(make, case, policy, tr, te)
  else:  # quadrant models; each sees training rows within MARGIN of its quadrant
    xy, pred = case["xy"], np.zeros(len(te))
    for qx, qy in itertools.product((0, 1), (0, 1)):
      lo, hi = np.array([qx, qy]) * 0.5, np.array([qx, qy]) * 0.5 + 0.5
      in_q = np.all((xy[te] >= lo) & ((xy[te] < hi) | (hi >= 1.0)), axis=1)
      if not in_q.any():
        continue
      near = tr[np.all((xy[tr] >= lo - MARGIN) & (xy[tr] <= hi + MARGIN), axis=1)]
      if len(near) < 20:
        near = tr
      pred[in_q] = _fit_predict(make, case, policy, near, te[in_q])
  w = policy["blend"]
  if w:
    idx = _knn(case["xy"][tr], case["xy"][te], K_BLEND)
    if case["link"] == "poisson":  # local rate times the row's own exposure
      local = (case["y"][tr] / _exposure(case)[tr])[idx].mean(1) * _exposure(case)[te]
    else:
      local = case["y"][tr][idx].mean(1)
    pred = (1 - w) * pred + w * local
  return pred


def score(make, case, policy) -> float:
  """Relative out-of-fold loss of one policy on one case (1.0 = oracle)."""
  if not valid(policy, case["link"]):
    raise ValueError(f"policy {key_of(policy)} is not valid for {case['link']}")
  pred = np.zeros(len(case["y"]))
  for f in np.unique(case["fold"]):
    te, tr = np.flatnonzero(case["fold"] == f), np.flatnonzero(case["fold"] != f)
    pred[te] = predict_fold(make, case, policy, tr, te)
  return procgen.relative_loss(case, pred)


# ---------------------------------------------------------------- models

class Linear:
  """Stand-in model for tests: least squares, or logistic regression by Newton steps."""

  def __init__(self, kind):
    self.kind = kind

  def fit(self, X, y):
    self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
    A = np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd])
    if self.kind == "regression":
      self.w = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
      self.w = np.zeros(A.shape[1])
      for _ in range(25):
        p = 1 / (1 + np.exp(-A @ self.w))
        H = A.T @ (A * (p * (1 - p))[:, None]) + 1e-3 * np.eye(A.shape[1])
        self.w -= np.linalg.solve(H, A.T @ (p - y))
    return self

  def _a(self, X):
    return np.column_stack([np.ones(len(X)), (X - self.mu) / self.sd]) @ self.w

  def predict(self, X):
    return self._a(X)

  def predict_proba(self, X):
    p = 1 / (1 + np.exp(-self._a(X)))
    return np.column_stack([1 - p, p])


def linear_maker(kind):
  return Linear(kind)


def tabicl_maker(n_estimators: int = 4, device: str = "cuda", seed: int = 0):
  """TabICLv2 (BSD-3), zero-shot. Imported lazily: only the GPU host has it."""
  from tabicl import TabICLClassifier, TabICLRegressor

  def make(kind):
    Est = TabICLClassifier if kind == "classification" else TabICLRegressor
    return Est(n_estimators=n_estimators, device=device, random_state=seed)
  return make
