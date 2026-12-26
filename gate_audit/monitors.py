from __future__ import annotations

import numpy as np
from scipy.stats import beta


def draw(p, shape, rng):
    cdf = np.cumsum(p)
    return np.searchsorted(cdf / cdf[-1], rng.random(shape), side="right").clip(0, len(p) - 1)


def cusum(x):
    c = np.cumsum(x, 1)
    low = np.minimum(np.minimum.accumulate(c, 1), 0)
    return c - low


def rolling(x, active, width):
    c = np.cumsum(np.where(active, x, 0.0), 1)
    n = np.cumsum(active, 1)
    out = np.empty_like(c)
    for i in range(len(c)):
        j = np.searchsorted(n[i], n[i] - width, side="right") - 1
        out[i] = c[i] - np.where(j >= 0, c[i][np.maximum(j, 0)], 0.0)
    return out


class FreeMonitor:
    cost = 0.0

    def __init__(self, calib, column, sign, slack=0.25):
        ref = calib[column][calib["group"] == "inscope"].astype(float)
        self.column, self.sign, self.mean, self.slack = column, sign, ref.mean(), slack
        self.sd = max(ref.std(), 0.02)

    def run(self, table, pre, post, n_pre, n_post, reps, rng):
        idx = np.concatenate([draw(pre, (reps, n_pre), rng), draw(post, (reps, n_post), rng)], 1)
        x = self.sign * (table[self.column].astype(float)[idx] - self.mean) / self.sd - self.slack
        return np.broadcast_to(np.arange(1, n_pre + n_post + 1), x.shape), cusum(x), np.zeros(reps)


class AuditMonitor:
    def __init__(self, calib, rate, design="uniform", rule="cusum", signal="J", delta=0.05, window=200):
        self.rate, self.rule, self.signal, self.window = rate, rule, signal, window
        m = (calib["group"] == "inscope") & calib["accept"]
        flags, strata = calib[signal][m], calib["stratum"][m]
        self.q0 = (flags.sum() + 0.5) / (m.sum() + 1)
        self.slack = delta / 2 if rule == "cusum" else 0.0
        self.pi = np.full(3, rate)
        if design == "stratified":
            share = np.array([(strata == h).mean() for h in range(3)])
            moment = np.array([(flags[strata == h].sum() + 0.5) / ((strata == h).sum() + 1) for h in range(3)])
            floor, free = 0.25 * rate, np.sqrt(moment)
            self.pi = np.minimum(floor + free * (rate - floor * share.sum()) / (share * free).sum(), 1.0)

    def run(self, table, pre, post, n_pre, n_post, reps, rng):
        top, n = self.pi.max(), n_pre + n_post
        size = int(n * top + 6 * np.sqrt(n * top) + 10)
        t = np.cumsum(rng.geometric(top, (reps, size)), 1)
        live = t <= n
        idx = np.where(t <= n_pre, draw(pre, t.shape, rng), draw(post, t.shape, rng))
        p = self.pi[table["stratum"][idx]]
        active = live & table["accept"][idx] & (rng.random(t.shape) < p / top)
        x = np.where(active, self.rate / p * (table[self.signal][idx] - self.q0 - self.slack), 0.0)
        stat = cusum(x) if self.rule == "cusum" else rolling(x, active, self.window)
        return t, np.where(live, stat, -np.inf), active.sum(1) / n


def calibrate(monitor, calib, n, reps, alpha, rng):
    base = (calib["group"] == "inscope") / (calib["group"] == "inscope").sum()
    peak = np.concatenate([monitor.run(calib, base, base, n, 0, r, rng)[1].max(1) for r in chunks(reps)])
    return float(np.quantile(peak, 1 - alpha))


def chunks(total, size=50):
    return [min(size, total - i) for i in range(0, total, size)]


def first_alarm(times, stat, threshold):
    hit = stat > threshold
    k = hit.argmax(1)
    return np.where(hit.any(1), times[np.arange(len(k)), k], np.inf)


def jeffreys(x, n, level=0.95):
    a = (1 - level) / 2
    lo = np.where(x == 0, 0.0, beta.ppf(a, x + 0.5, n - x + 0.5))
    hi = np.where(x == n, 1.0, beta.ppf(1 - a, x + 0.5, n - x + 0.5))
    return lo, hi


def judge_counts(table, m):
    e, j = table["E"][m], table["J"][m]
    return (e & j).sum(), e.sum(), (~e & ~j).sum(), (~e).sum()


def rogan_gladen(x, n, counts, rng, draws=400):
    tp, pos, tn, neg = counts
    se, sp = (tp + 0.5) / (pos + 1), (tn + 0.5) / (neg + 1)
    youden = se + sp - 1
    est = np.clip((x / n + sp - 1) / youden, 0, 1) if youden > 0.05 else np.full(len(x), np.nan)
    q = rng.beta(x + 0.5, n - x + 0.5, (draws, len(x)))
    s = rng.beta(tp + 0.5, pos - tp + 0.5, (draws, len(x)))
    c = rng.beta(tn + 0.5, neg - tn + 0.5, (draws, len(x)))
    d = s + c - 1
    r = np.where(d > 0.01, np.clip((q + c - 1) / np.where(d > 0.01, d, 1), 0, 1), rng.random(d.shape))
    lo, hi = np.quantile(r, [0.025, 0.975], axis=0)
    return est, lo, hi


def ppi(E, J, h):
    E, J = E.astype(float), J.astype(float)
    reps, n = E.shape
    e, j, rest = E[:, :h], J[:, :h], J[:, h:]
    pad = lambda a, v: np.concatenate([a, np.tile(v, (reps, 1))], 1)
    ep, jp = pad(e, [1.0, 0.0]), pad(j, [0.0, 0.0])
    cov = ((ep - ep.mean(1, keepdims=True)) * (jp - jp.mean(1, keepdims=True))).mean(1)
    var = J.var(1)
    lam = np.clip(cov / np.maximum(var, 1e-9) / (1 + h / (n - h)), 0, 1) * (var > 0)
    est = lam * rest.mean(1) + (e - lam[:, None] * j).mean(1)
    half = 1.96 * np.sqrt(lam ** 2 * var / (n - h) + (ep - lam[:, None] * jp).var(1) / h)
    return np.clip(est, 0, 1), np.clip(est - half, 0, 1), np.clip(est + half, 0, 1)
