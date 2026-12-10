"""Varied training schedules (reward environments) for the MDPL RNN.

Separate add-on: nothing else imports this file, so the original training is unchanged.
Use it through make_schedules.py (save a set) and pretrain_schedules.py (train on them).
"""
import numpy as np
# ---------------------------------------------------------------------------
# Varied training schedules
# ---------------------------------------------------------------------------
# A schedule is a 3x3x3 array of reward probabilities (axes: pattern, shape, color, as in
# generateinput). Schedules are built in log-odds space from three ingredients:
#   features      - an additive effect of each feature value (generalizes across objects)
#   conjunctions  - effects of pairs of feature values (e.g. shape x color)
#   objects       - an independent value for each object (no generalization)
# Mixing them in different proportions gives environments that reward different strategies.

FAMILIES = ("random", "feature", "conjunction", "mixed", "mdprl_like")


def _zscore(a):
    a = a - a.mean()
    s = a.std()
    return a / s if s > 0 else a


def _feature_part(rng, dim_weights=None):
    """Additive feature effects. dim_weights sets how informative each of the 3 dimensions is."""
    w = rng.dirichlet(np.ones(3)) if dim_weights is None else np.asarray(dim_weights, float)
    out = np.zeros((3, 3, 3))
    for ax in range(3):
        levels = rng.normal(size=3)
        shape = [1, 1, 1]; shape[ax] = 3
        out = out + np.sqrt(w[ax]) * levels.reshape(shape)
    return _zscore(out)


def _conjunction_part(rng, pair_weights=None):
    """Pairwise effects: one random 3x3 table for each pair of dimensions, with main effects removed."""
    w = rng.dirichlet(np.ones(3)) if pair_weights is None else np.asarray(pair_weights, float)
    out = np.zeros((3, 3, 3))
    for k, (a, b) in enumerate([(0, 1), (0, 2), (1, 2)]):
        t = rng.normal(size=(3, 3))
        t = t - t.mean(0, keepdims=True) - t.mean(1, keepdims=True) + t.mean()   # pure interaction
        shape = [1, 1, 1]; shape[a] = 3; shape[b] = 3
        out = out + np.sqrt(w[k]) * t.reshape(shape)
    return _zscore(out)


def _object_part(rng):
    return _zscore(rng.normal(size=(3, 3, 3)))


def make_schedule(rng, w_feature, w_conjunction, w_object, spread=None, dim_weights=None, pair_weights=None):
    """Combine the three ingredients; weights are the share of log-odds variance from each.
    `spread` scales log-odds (bigger = probabilities closer to 0 and 1); random if not given."""
    w = np.array([w_feature, w_conjunction, w_object], float)
    w = w / w.sum()
    logit = (np.sqrt(w[0]) * _feature_part(rng, dim_weights)
             + np.sqrt(w[1]) * _conjunction_part(rng, pair_weights)
             + np.sqrt(w[2]) * _object_part(rng))
    spread = rng.uniform(0.8, 2.0) if spread is None else spread
    p = 1 / (1 + np.exp(-spread * _zscore(logit)))
    return np.clip(p, 0.02, 0.98)


def sample_schedule(rng, family):
    """Draw one schedule from a named family."""
    if family == "random":            # the notebook's prob_rand: every object independent
        return rng.uniform(0, 1, size=(3, 3, 3))
    if family == "feature":           # mostly additive feature effects
        return make_schedule(rng, 0.85, 0.05, 0.10)
    if family == "conjunction":       # mostly pairs of features
        return make_schedule(rng, 0.10, 0.80, 0.10)
    if family == "mixed":             # random proportions of all three
        return make_schedule(rng, *rng.dirichlet(np.ones(3)))
    if family == "mdprl_like":        # like the human schedule: one informative feature +
        ax = rng.integers(3)          # a conjunction of the other two, at random positions
        dims = np.eye(3)[ax]
        pairs = np.zeros(3); pairs[{0: 2, 1: 1, 2: 0}[ax]] = 1   # the pair not involving ax
        return make_schedule(rng, 0.45, 0.50, 0.05, dim_weights=dims, pair_weights=pairs)
    raise ValueError(f"unknown family {family!r}; choose from {FAMILIES}")


def parse_mix(spec):
    """'random:1,feature:1,conjunction:1,mixed:1' -> (families, probabilities)."""
    names, weights = [], []
    for part in spec.split(","):
        name, _, wt = part.partition(":")
        name = name.strip()
        if name not in FAMILIES:
            raise ValueError(f"unknown family {name!r}; choose from {FAMILIES}")
        names.append(name)
        weights.append(float(wt) if wt else 1.0)
    w = np.array(weights) / sum(weights)
    return names, w


def schedule_sampler(mix="random:1,feature:1,conjunction:1,mixed:1", schedules=None):
    """Return a function rng -> (schedule, family). If `schedules` (an array of saved schedules
    with their family names) is given, draws from that fixed set instead."""
    if schedules is not None:
        probs, fams = schedules
        return lambda rng: (lambda i: (probs[i], fams[i]))(rng.integers(len(probs)))
    names, w = parse_mix(mix)
    return lambda rng: (lambda f: (sample_schedule(rng, f), f))(names[rng.choice(len(names), p=w)])


def decompose(prob):
    """Share of variance in a schedule explained by features, feature pairs and single objects
    (balanced 3x3x3 ANOVA on the probabilities)."""
    p = np.asarray(prob, float)
    g = p.mean()
    m = [p.mean(axis=tuple(a for a in range(3) if a != k), keepdims=True) - g for k in range(3)]
    main = m[0] + m[1] + m[2]
    two = np.zeros_like(p)
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        c = 3 - a - b
        two = two + p.mean(axis=c, keepdims=True) - g - m[a] - m[b]
    resid = p - g - main - two
    total = ((p - g) ** 2).sum()
    if total == 0:
        return dict(feature=0.0, conjunction=0.0, object=0.0)
    return dict(feature=(main ** 2).sum() / total, conjunction=(two ** 2).sum() / total,
                object=(resid ** 2).sum() / total)
