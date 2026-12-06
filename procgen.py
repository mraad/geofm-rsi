"""Synthetic spatial processes with known truth, for searching and auditing harness policies.

A case is one process drawn on the unit square: sample locations, covariates, a target, the true mean of
the target at every location, and spatial block folds. Because the true mean is known, every case has an
exact oracle loss (the loss of predicting the true mean), and any method's loss can be divided by it.

Families combine a coefficient surface (smooth, linear, step, patches), a link (gaussian, binary, poisson
with exposure) and a sampling design (uniform, clustered). `slx` adds the neighbour mean of a covariate to
the gaussian mean (a spatial lag of X).
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache

import numpy as np

PROTOCOL = {"samples": 400, "blocks": 5, "folds": 5, "neighbours_slx": 8, "loss_cap": 10.0}

# family -> (surface, link, sampling, slx)
FAMILIES = {
  "gauss_smooth": ("smooth", "gaussian", "uniform", False),
  "gauss_linear": ("linear", "gaussian", "uniform", False),
  "gauss_step": ("step", "gaussian", "uniform", False),
  "gauss_slx": ("smooth", "gaussian", "uniform", True),
  "binary_smooth": ("smooth", "binary", "uniform", False),
  "poisson_smooth": ("smooth", "poisson", "uniform", False),
  # audit only: combinations the search never sees
  "gauss_patches": ("patches", "gaussian", "uniform", False),
  "poisson_step": ("step", "poisson", "uniform", False),
  "gauss_smooth_clustered": ("smooth", "gaussian", "clustered", False),
}
SEARCH = ("gauss_smooth", "gauss_linear", "gauss_step", "gauss_slx", "binary_smooth", "poisson_smooth")
UNSEEN = ("gauss_patches", "poisson_step", "gauss_smooth_clustered")
PARTITIONS = ("development", "selection", "audit")

# Disjoint parameter bands per partition: (bump length scale, gaussian noise sd, linear-predictor scale).
# The audit has the shortest length scales and the most noise: sharper, harder processes than the search saw.
BANDS = {
  "development": ((0.20, 0.30), (0.30, 0.50), (0.8, 1.0)),
  "selection": ((0.30, 0.40), (0.50, 0.70), (1.0, 1.2)),
  "audit": ((0.10, 0.20), (0.70, 0.90), (1.2, 1.4)),
}


def digest(value) -> str:
  return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def rng_for(*parts) -> np.random.Generator:
  return np.random.default_rng(int(digest(parts)[:16], 16))


def surface(kind: str, uv: np.ndarray, rng: np.random.Generator, scale: float) -> np.ndarray:
  """One coefficient surface on the unit square, roughly in [-1, 1] before shifting."""
  u, v = uv[:, 0], uv[:, 1]
  if kind == "smooth":  # sum of three Gaussian bumps of random sign
    out = np.zeros(len(uv))
    for _ in range(3):
      c, s = rng.uniform(0, 1, 2), rng.choice([-1.0, 1.0])
      out += s * np.exp(-((u - c[0]) ** 2 + (v - c[1]) ** 2) / (2 * scale ** 2))
    return out
  t = rng.uniform(0, np.pi)
  proj = (u - 0.5) * np.cos(t) + (v - 0.5) * np.sin(t)
  if kind == "linear":
    return 1.4 * proj
  if kind == "step":
    return np.where(proj > rng.uniform(-0.2, 0.2), 1.0, -1.0)
  if kind == "patches":  # four Voronoi regions with constant values
    centres, values = rng.uniform(0, 1, (4, 2)), rng.uniform(-1, 1, 4)
    return values[((uv[:, None, :] - centres[None]) ** 2).sum(-1).argmin(1)]
  raise ValueError(f"unknown surface {kind!r}")


def locations(design: str, n: int, rng: np.random.Generator) -> np.ndarray:
  if design == "uniform":
    return rng.uniform(0, 1, (n, 2))
  if design == "clustered":  # five clusters; large empty areas between them
    centres = rng.uniform(0.1, 0.9, (5, 2))
    return np.clip(centres[rng.integers(0, 5, n)] + rng.normal(0, 0.06, (n, 2)), 0, 1)
  raise ValueError(f"unknown design {design!r}")


def block_folds(xy: np.ndarray, blocks: int, folds: int, seed) -> np.ndarray:
  """Spatial block folds: a blocks x blocks grid of cells, cells assigned to folds by a seeded permutation
  (the same rule as geo-fm `data.block_folds`). Every fold is guaranteed at least one row."""
  cell = np.minimum((xy * blocks).astype(int), blocks - 1)
  cid = cell[:, 0] * blocks + cell[:, 1]
  for attempt in range(100):
    fold = rng_for("folds", seed, attempt).permutation(blocks * blocks)[cid] % folds
    if len(np.unique(fold)) == folds:
      return fold
  raise ValueError("could not place a row in every fold")


def nearest_mean(xy: np.ndarray, values: np.ndarray, k: int) -> np.ndarray:
  """Mean of `values` over the k nearest other rows (self excluded)."""
  d = ((xy[:, None, :] - xy[None]) ** 2).sum(-1)
  np.fill_diagonal(d, np.inf)
  return values[np.argsort(d, axis=1)[:, :k]].mean(1)


def make_case(family: str, seed: int, partition: str) -> dict:
  surf, link, design, slx = FAMILIES[family]
  rng = rng_for("case", family, seed, partition)
  (llo, lhi), (slo, shi), (elo, ehi) = BANDS[partition]
  scale, noise, eta_scale = rng.uniform(llo, lhi), rng.uniform(slo, shi), rng.uniform(elo, ehi)
  n = PROTOCOL["samples"]
  xy = locations(design, n, rng)
  X = rng.standard_normal((n, 2))
  B = np.column_stack([surface(surf, xy, rng, scale) for _ in range(3)])  # intercept, b1, b2
  eta = eta_scale * (0.5 * B[:, 0] + (1 + 0.5 * B[:, 1]) * X[:, 0] + B[:, 2] * X[:, 1])
  if slx:
    eta = eta + 1.5 * nearest_mean(xy, X[:, 0], PROTOCOL["neighbours_slx"])
  features, names = X, ["x1", "x2"]
  if link == "gaussian":
    mu = 3.0 + eta
    y = mu + rng.normal(0, noise, n)
  elif link == "binary":
    mu = 1 / (1 + np.exp(-eta))
    y = (rng.random(n) < mu).astype(float)
  elif link == "poisson":  # exposure varies by location and enters as a covariate, as in the Tokyo set
    expo = np.exp(rng.normal(1.5, 0.5, n))
    mu = expo * np.exp(0.6 * eta - 0.3)
    y = rng.poisson(mu).astype(float)
    features, names = np.column_stack([X, np.log(expo)]), ["x1", "x2", "log_exposure"]
  else:
    raise ValueError(link)
  fold = block_folds(xy, PROTOCOL["blocks"], PROTOCOL["folds"], (family, seed, partition))
  return {"key": f"{partition}/{family}/{seed}", "family": family, "link": link, "xy": xy, "X": features,
          "names": names, "y": y, "mu": mu, "fold": fold,
          "params": {"scale": scale, "noise": noise, "eta_scale": eta_scale}}


@lru_cache(maxsize=None)
def cases(seed: int, partition: str) -> tuple:
  families = SEARCH + (UNSEEN if partition == "audit" else ())
  return tuple(make_case(f, seed, partition) for f in families)


def loss(link: str, y: np.ndarray, pred: np.ndarray) -> float:
  """Mean loss: squared error (gaussian), log loss (binary), Poisson deviance (poisson)."""
  if link == "gaussian":
    return float(np.mean((y - pred) ** 2))
  if link == "binary":
    p = np.clip(pred, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
  if link == "poisson":
    m = np.maximum(pred, 1e-6)
    return float(np.mean(2 * (np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / m), 0.0) - (y - m))))
  raise ValueError(link)


def oracle_loss(case: dict) -> float:
  return loss(case["link"], case["y"], case["mu"])


def relative_loss(case: dict, pred: np.ndarray) -> float:
  """Loss over the oracle's loss on the same rows (1.0 is the oracle), capped so one blow-up cannot own a mean."""
  return min(loss(case["link"], case["y"], pred) / oracle_loss(case), PROTOCOL["loss_cap"])
