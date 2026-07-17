"""rocket-r4 — weighted TRIMMED-MEAN-of-log-odds fusion of four components.

    l_c   = logit(component c's P(bot))
    drop  = argmax_c |l_c - weighted_mean(l)|     # the lone outlier, per chunk
    z     = weighted_mean(l over the surviving three components)
    r4    = sigmoid(z)

Components (unchanged from the dragon-0 recipe — this is a fine-tune, not a rewrite):
  stack  StackingClassifier(LGBM+XGB+CatBoost+ET+RF -> LR meta) on the phasberg view
  mono   sign-constrained XGBoost vote on the phasberg view (drift-stable)
  mlp    PCA -> MLP vote on the v2+phasberg UNION (a non-tree family; decorrelated)
  drse   drift-robust subspace ensemble on the v2 view (a feature space no other
         component sees)

Why a trimmed mean (r2 is the untrimmed mean, r3 is the median):
  The plain mean of log-odds keeps all four confidences and is dragged by any single
  mis-calibrated one; the median is robust but throws away three of the four votes. The
  trimmed mean removes exactly the ONE component whose log-odds is furthest from the
  chunk's weighted mean, then averages the surviving three at full magnitude. It keeps the
  confidence that separates the top of the ranking while still refusing to let one
  drifted component set the score — the middle path between r2 and r3.

The outlier is chosen per chunk and by DEVIATION, not by identity: whichever component
disagrees most with the consensus for this chunk is the one dropped, and its weight is
removed from the denominator so the remaining three re-normalise cleanly. The sigmoid at
the end is monotone in z, so it changes no ordering and therefore no reward.

Defined PER SAMPLE, like the mean and the median and unlike rank fusion — a one-chunk
probe fuses the same way a full validator batch does, and train == serve exactly.

blend() is the ONE definition of the aggregation. train_rocket.py's walk-forward calls
this exact function to score candidate weights, and RocketEnsemble.score() calls it to
serve. A drift between a trainer copy and a serving copy silently invalidates the whole
walk-forward, so there is exactly one.

Picklable. stack/mono take phasberg; mlp takes hstack([v2, phasberg]); drse takes v2.
"""

import numpy as np

from variant import W_PRIOR

PARTS = ("stack", "mono", "mlp", "drse")

# Clip before the log so a component returning a hard 0.0/1.0 cannot produce an
# infinite log-odds and swallow the mean before the trim can remove it.
_EPS = 1e-6


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=float), -60.0, 60.0)))


def blend(parts, weights=None):
    """Weighted trimmed mean of per-component log-odds, mapped back through a sigmoid.

    parts: {component name -> P(bot) array}, all the same length. For each chunk the
    single component whose log-odds deviates most from that chunk's weighted mean is
    dropped, and the remaining three are averaged with their weights re-normalised.
    """
    w = dict(weights or W_PRIOR)
    wv = np.array([w[k] for k in PARTS], dtype=float)   # (4,)
    total = float(wv.sum())
    if total <= 0:
        raise ValueError(f"blend weights must sum > 0, got {w}")

    L = np.vstack([_logit(parts[k]) for k in PARTS])    # (4, n)
    wmean = (wv[:, None] * L).sum(axis=0) / total       # (n,) full weighted mean
    drop = np.argmax(np.abs(L - wmean[None, :]), axis=0)  # (n,) outlier index per chunk

    keep = np.ones_like(L, dtype=bool)
    keep[drop, np.arange(L.shape[1])] = False
    W = np.broadcast_to(wv[:, None], L.shape) * keep    # dropped component's weight -> 0
    z = (W * L).sum(axis=0) / W.sum(axis=0)             # mean over the surviving three
    return _sigmoid(z)


class RocketEnsemble:
    """The served rocket-r4 model. Holds its four fitted components + column order."""

    variant = "r4"
    fusion = "weighted-trimmed-logit"

    def __init__(self, stack, mono, mlp, drse, cols_ph, cols_v2, weights=None):
        self.stack = stack
        self.mono = mono
        self.mlp = mlp
        self.drse = drse
        self.cols_ph = cols_ph
        self.cols_v2 = cols_v2
        self.weights = dict(weights) if weights else dict(W_PRIOR)

    def components(self, Xph, Xv2):
        """Per-component P(bot). Kept separate from blend() so the trainer can fit
        once per walk-forward date and then score every candidate weighting off the
        same predictions."""
        Xph = np.asarray(Xph, dtype=float)
        Xv2 = np.asarray(Xv2, dtype=float)
        Xun = np.hstack([Xv2, Xph])
        return {
            "stack": self.stack.predict_proba(Xph)[:, 1],
            "mono": self.mono.predict_proba(Xph)[:, 1],
            "mlp": self.mlp.predict_proba(Xun)[:, 1],
            "drse": self.drse.predict_proba(Xv2)[:, 1],
        }

    def score(self, Xph, Xv2):
        """Xph: phasberg matrix in cols_ph order; Xv2: v2 matrix in cols_v2 order."""
        return blend(self.components(Xph, Xv2), self.weights)
