"""rocket-r4 "trimmed" — this miner's identity and tuned hyper-parameters.

Everything that separates this miner from its siblings (r1 rank-fusion,
r3 consensus-fusion, r5 power-fusion) lives in this file and in rocket_ensemble.py.
The feature views, the data loader and the promotion guards are shared — the
*model* is not.

r4 in one line: the dragon-0 four components, fused by a WEIGHTED TRIMMED MEAN of their
log-odds — drop the single most-extreme component per chunk, average the rest — with the
blend weights fitted by walk-forward.

Why a trimmed mean rather than the plain mean (r2) or the median (r3):
  It sits deliberately between them. The plain mean of log-odds keeps every component's
  confidence and is hostage to a single bad one; the median is robust but discards three
  quarters of the information. The trimmed mean removes only the ONE component whose
  log-odds is furthest from the consensus for that chunk and then averages the remaining
  three at full magnitude. So it keeps the confidence-preserving behaviour that helps the
  top of the ranking (r2's strength) while still neutralising a lone outlier the way the
  median does (r3's strength) — one drifting component is dropped, not averaged in, but
  three healthy agreeing components still speak at full volume.

  The cost, stated plainly: it assumes the outlier is the wrong one. When exactly one
  component is right because it saw something the others could not, r4 is the fusion most
  likely to throw that signal away. It is a bet that, on the live validator distribution,
  a component that disagrees with the other three is more often stale than prescient.

This prior is a hypothesis, not a result. train_rocket.py walk-forward-scores every
candidate in W_GRID on held-out dates and only moves off the prior when the data
pays for it by more than W_SELECT_MARGIN.
"""

# --- published identity (mirrored into the manifest) ------------------------ #
SLUG = "r4"
FAMILY = "trimmed-fusion"
VERSION = "5.4"
FRAMEWORK = "sklearn-stack+monotone-xgb+pca-mlp+drse/weighted-trimmed-mean-logit-fusion"
SUMMARY = (
    "Weighted trimmed mean of four components' log-odds — the single most-extreme "
    "component is dropped per chunk and the remaining three are averaged — over three "
    "feature views (phasberg / union / v2). Blend weights selected by walk-forward."
)

# --- blend weights --------------------------------------------------------- #
# Prior = where this variant believes the optimum sits. W_GRID[0] MUST be the prior
# (train_rocket.py falls back to it when nothing beats it convincingly). Because the trim
# already handles the odd outlier, r4 can afford to lean on the two best-calibrated
# components (stack, mlp) and hand the under-confident DRSE the family's lowest share.
W_PRIOR = {"stack": 0.32, "mono": 0.22, "mlp": 0.28, "drse": 0.18}
W_GRID = [
    W_PRIOR,
    {"stack": 0.30, "mono": 0.22, "mlp": 0.28, "drse": 0.20},
    {"stack": 0.34, "mono": 0.22, "mlp": 0.26, "drse": 0.18},
    {"stack": 0.30, "mono": 0.24, "mlp": 0.28, "drse": 0.18},
    {"stack": 0.32, "mono": 0.20, "mlp": 0.30, "drse": 0.18},
    {"stack": 0.28, "mono": 0.22, "mlp": 0.30, "drse": 0.20},
    {"stack": 0.34, "mono": 0.20, "mlp": 0.28, "drse": 0.18},
]
# Reward gain required before abandoning the prior. The walk-forward pool is only a
# few dates deep, so a hair's-breadth win is noise, not evidence.
W_SELECT_MARGIN = 0.002

# --- component hyper-parameters -------------------------------------------- #
# The trim protects against one mis-behaving component, so r4 can push the remaining
# three for separation without fearing that a single sharp-but-wrong logit poisons the
# average: a lightly regularised meta-learner (meta_c 0.5), a slightly larger CatBoost,
# and a marginally deeper RF. The mono prior gains a touch of gamma so the constrained
# trees split a little more conservatively (they are the component most likely to be the
# one trimmed on a drifted date, and a cleaner mono means fewer needless trims).
SEED = 14

STACK = dict(
    lgb_n=650, lgb_lr=0.025, lgb_leaves=95,
    xgb_n=560, xgb_lr=0.040, xgb_depth=5,
    cat_n=680, cat_lr=0.032, cat_depth=7,
    et_n=600, et_depth=16,
    rf_n=520, rf_depth=17,
    meta_c=0.5, cv=5,
)
MONO = dict(k=3, n=500, lr=0.030, depth=5, min_child_weight=3,
            subsample=0.86, colsample=0.75, reg_lambda=2.0, gamma=0.35)
MLP = dict(k=3, pca=58, hidden=(96,), alpha=1.1, max_iter=800)
DRSE = dict(n=10, ff=0.76, seed=24)

# --- monotone-constraint mining -------------------------------------------- #
# Slightly stricter than the reference: a constraint that only just clears the bar is
# exactly the kind of shaky signal that makes the mono component the odd-one-out the trim
# then discards, so r4 would rather constrain fewer, surer columns.
MONO_MIN_DATES = 4
MONO_MIN_AGREE = 0.72
MONO_MIN_RHO = 0.045
