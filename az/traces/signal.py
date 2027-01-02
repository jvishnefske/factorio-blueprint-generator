"""The signal test: does any (label family, extractor) pair carry a learnable signal?

An epoch of AlphaZero training on traces may start only if at least one pair shows a
measurable signal on HELD-OUT SEEDS (maps the probes never saw) against honest null baselines.
Nothing here assumes which signal training will find: every registered family is tried with
every registered extractor.

For one pair:

* train rows come from the train traces, test rows from the held-out traces; the two seed sets
  must be disjoint (``check_split`` raises ``ValueError`` otherwise);
* a PROBE is fitted with numpy only (no torch): ridge regression / L2 multinomial logistic
  regression ("linear") and a 1-hidden-layer MLP trained with Adam ("mlp"), several strengths
  each. The better candidate is chosen on a validation split drawn BY SEED from the train
  seeds, never from the held-out ones; inputs are standardised on the train rows, regression
  targets on the train rows too. The loss is the MSE of the standardised targets (regress) or
  the log-loss (class), on the held-out rows;
* NULLS, all scored on the same held-out rows:
    (i)   constant: the train mean / class prior;
    (ii)  step-index only: the same probe procedure on progress terms, the milestone tag and
          (families that have it) the primitive kind of the step, i.e. "how far along the
          mission is", without looking at the state;
    (iii) label-shuffled control: the chosen probe refitted ``n_shuffle`` times on train labels
          whose link to the state is broken, scored on the held-out rows. Its 5th percentile is
          the bar the probe must clear. By default the label sequences are permuted BETWEEN train
          traces (``shuffle="traces"``); shuffling inside each trace (``shuffle="within"``) keeps
          the between-trace association (a coal level that predicts a trace's failure rate), so it
          rejects every trace-level signal, and is offered as the stricter option;
* SIGNAL needs all three: skill = 1 - loss_probe / min(loss_const, loss_step) > margin; the
  lower end of a one-sided 95% seed-block bootstrap interval of that skill (held-out seeds
  resampled with replacement, ``n_boot`` times) above 0; and loss_probe under the shuffled
  control's 5th percentile.

Verdicts: SIGNAL, NO-SIGNAL, INSUFFICIENT (fewer than 3 held-out seeds, fewer than 2 train
seeds, or fewer than ``min_rows`` rows: never SIGNAL) and DEGENERATE (the pooled train labels
cannot be learned: one class, constant targets, no rows: skipped, no result is faked).

Cost: rows are subsampled uniformly (seeded) to ``max_train_rows`` / ``max_test_rows``; the
probes are small (hidden 32, 50 epochs). On one core the full table (11 families x 2
extractors) takes about 12 s for 24 synthetic traces of 60 steps and about 80 s for 60 traces
of 200 steps. Deterministic given ``seed``.

CLI: ``python -m az.traces.signal --train ROOT --heldout ROOT [--out FILE.json]``; the exit
status is 0 when at least one pair has a signal, 1 when none does (the epoch must not train),
2 for an unusable split.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from az.traces import features as F
from az.traces import labels as L
from az.traces.format import Trace
from factorio_bot.safepath import SCRATCH_ROOT, confined

DEFAULT_MARGIN = 0.02
MIN_HELDOUT_SEEDS = 3
MIN_TRAIN_SEEDS = 2
EPS_CLASS = 1e-3  # probability floor of a class absent from the train rows
P_CLIP = 1e-4  # a probability below this counts as this in the log-loss
VERDICTS = ("SIGNAL", "NO-SIGNAL", "INSUFFICIENT", "DEGENERATE")


# --------------------------------------------------------------------------------------------
# probes (numpy only)


@dataclass(frozen=True)
class ProbeSpec:
    name: str  # "linear" | "mlp"
    l2: float
    hidden: int = 0
    epochs: int = 50
    lr: float = 0.03
    batch: int = 512


PROBE_SPECS = (
    ProbeSpec("linear", 0.01),
    ProbeSpec("linear", 0.3),
    ProbeSpec("linear", 10.0),
    ProbeSpec("mlp", 1e-3, hidden=32, lr=0.01),
    ProbeSpec("mlp", 3e-2, hidden=32, lr=0.01),
)


def _stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(0)
    sd = x.std(0)
    return mu, np.where(sd < 1e-9, 1.0, sd)


def _scale(x: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((x - mu) / sd, -10.0, 10.0)


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _init_params(d: int, h: int, o: int, rng) -> list[np.ndarray]:
    if h:
        return [
            rng.normal(0.0, math.sqrt(2.0 / d), (d, h)),
            np.zeros(h),
            rng.normal(0.0, math.sqrt(1.0 / h), (h, o)),
            np.zeros(o),
        ]
    return [rng.normal(0.0, 0.01, (d, o)), np.zeros(o)]


def _batch_grads(xb, tb, params, h: int, kind: str, mask_b, o: int, l2: float) -> list[np.ndarray]:
    hidden = None  # (pre-activation, activation) of the hidden layer, when there is one
    if h:
        z = xb @ params[0] + params[1]
        a = np.maximum(z, 0.0)
        out = a @ params[2] + params[3]
        hidden = (z, a)
    else:
        out = xb @ params[0] + params[1]
    if kind == "class":
        g = (_softmax(out) - tb) / len(xb)
    else:
        g = 2.0 * mask_b * (out - tb) / (len(xb) * o)
    if hidden is not None:
        z, a = hidden
        gw2 = a.T @ g
        ga = (g @ params[2].T) * (z > 0)
        grads = [xb.T @ ga, ga.sum(0), gw2, g.sum(0)]
        reg = (0, 2)
    else:
        grads = [xb.T @ g, g.sum(0)]
        reg = (0,)
    for i in reg:
        grads[i] = grads[i] + l2 * params[i]
    return grads


def _adam_step(params, m, v, grads, step: int, lr: float) -> None:
    b1_corr = 1 - 0.9**step
    b2_corr = 1 - 0.999**step
    for i, gr in enumerate(grads):
        m[i] = 0.9 * m[i] + 0.1 * gr
        v[i] = 0.999 * v[i] + 0.001 * gr * gr
        mh = m[i] / b1_corr
        vh = v[i] / b2_corr
        params[i] = params[i] - lr * mh / (np.sqrt(vh) + 1e-8)


def _adam_fit(xs, t, kind, spec: ProbeSpec, rng, mask=None):
    """Minibatch Adam on the mean loss (+ l2/2 |W|^2). `t`: one-hot [n, K] for class, targets
    [n, d] for regress (with `mask` weights). Returns the parameter list."""
    n, d = xs.shape
    o = t.shape[1]
    h = spec.hidden
    params = _init_params(d, h, o, rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    bs = min(spec.batch, n)
    for _ in range(spec.epochs):
        order = rng.permutation(n)
        for s in range(0, n, bs):
            idx = order[s : s + bs]
            mask_b = None if mask is None else mask[idx]
            grads = _batch_grads(xs[idx], t[idx], params, h, kind, mask_b, o, spec.l2)
            step += 1
            _adam_step(params, m, v, grads, step, spec.lr)
    return params


class Predictor:
    """A fitted probe: standardises its inputs and returns predictions in the units it was
    fitted on (regress) or probabilities over ALL classes (class)."""

    def __init__(self, kind, spec, mu, sd, params, ymu=None, ysd=None, present=None, n_classes=0):
        self.kind, self.spec, self.mu, self.sd, self.params = kind, spec, mu, sd, params
        self.ymu, self.ysd, self.present, self.n_classes = ymu, ysd, present, n_classes

    def _raw(self, x: np.ndarray) -> np.ndarray:
        xs = _scale(x, self.mu, self.sd)
        p = self.params
        if self.spec.name == "linear" and self.kind == "regress":
            return xs @ p[0] + p[1]
        if self.spec.hidden:
            return np.maximum(xs @ p[0] + p[1], 0.0) @ p[2] + p[3]
        return xs @ p[0] + p[1]

    def predict(self, x: np.ndarray) -> np.ndarray:
        out = self._raw(x)
        if self.kind == "regress":
            return out * self.ysd + self.ymu
        return _expand(_softmax(out), self.present, self.n_classes)


def _expand(p: np.ndarray, present: np.ndarray, n_classes: int) -> np.ndarray:
    """Probabilities over the present classes -> over all classes; absent ones get a floor."""
    full = np.full((p.shape[0], n_classes), EPS_CLASS)
    full[:, present] = p * (1.0 - EPS_CLASS * (n_classes - len(present)))
    return full


def fit_probe(x, y, mask, kind, spec: ProbeSpec, rng, n_classes: int | None = None) -> Predictor:
    """Fit one probe. `y`: int class ids [n] (class) or targets [n, d] (regress); `mask`
    (regress) marks the observed cells, unobserved ones carry no loss."""
    mu, sd = _stats(x)
    xs = _scale(x, mu, sd)
    if kind == "class":
        present = np.unique(y)
        t = (y[:, None] == present[None, :]).astype(np.float64)
        params = _adam_fit(xs, t, "class", spec, rng)
        return Predictor("class", spec, mu, sd, params, present=present, n_classes=n_classes)
    w = mask.astype(np.float64)
    cnt = np.maximum(w.sum(0), 1.0)
    ymu = (np.where(mask, y, 0.0)).sum(0) / cnt
    ysd = np.sqrt((w * (np.where(mask, y, ymu) - ymu) ** 2).sum(0) / cnt)
    ysd = np.where(ysd < 1e-9, 1.0, ysd)
    t = (np.where(mask, y, ymu) - ymu) / ysd
    if spec.name == "linear":
        lam = spec.l2
        a = xs.T @ xs / len(xs) + lam * np.eye(xs.shape[1])
        b = xs.T @ t / len(xs)
        w1 = np.linalg.solve(a, b)
        params = [w1, np.zeros(t.shape[1])]
    else:
        params = _adam_fit(xs, t, "regress", spec, rng, mask=w)
    return Predictor("regress", spec, mu, sd, params, ymu=ymu, ysd=ysd)


def _row_loss(kind, pred, y, mask) -> np.ndarray:
    """Per-row loss: mean over observed targets of the squared error, or -log p(true class)."""
    if kind == "class":
        p = pred[np.arange(len(y)), y]
        return -np.log(np.clip(p, P_CLIP, 1.0))
    w = mask.astype(np.float64)
    return (w * (pred - y) ** 2).sum(1) / np.maximum(w.sum(1), 1.0)


def select_probe(x, y, mask, groups, kind, rng, n_classes=None) -> ProbeSpec:
    """The candidate with the lowest validation loss; the validation rows are whole groups
    (seeds) held out of the fitting rows. Ties keep the earlier (simpler) candidate."""
    ug = np.unique(groups)
    if len(ug) < 2:
        return PROBE_SPECS[1]
    order = rng.permutation(ug)
    n_val = max(1, int(round(0.25 * len(ug))))
    val = np.isin(groups, order[:n_val])
    best, best_loss = PROBE_SPECS[0], math.inf
    for spec in PROBE_SPECS:
        pred = fit_probe(x[~val], y[~val], mask[~val], kind, spec, rng, n_classes)
        loss = float(_row_loss(kind, pred.predict(x[val]), y[val], mask[val]).mean())
        if loss < best_loss - 1e-12:
            best, best_loss = spec, loss
    return best


# --------------------------------------------------------------------------------------------
# data assembly


@dataclass
class _Pool:
    """Pooled rows of one (family, extractor) pair."""

    x: np.ndarray  # extractor features + context
    null: np.ndarray  # step-index null inputs
    y: np.ndarray
    mask: np.ndarray
    seed: np.ndarray
    block: np.ndarray  # trace number

    def __len__(self) -> int:
        return len(self.y)

    def take(self, idx: np.ndarray) -> _Pool:
        return _Pool(
            self.x[idx],
            self.null[idx],
            self.y[idx],
            self.mask[idx],
            self.seed[idx],
            self.block[idx],
        )


def _pool(label_sets: list[L.LabelSet], feats: list[np.ndarray]) -> _Pool:
    xs, nulls, ys, ms, seeds, blocks = [], [], [], [], [], []
    for b, (ls, fx) in enumerate(zip(label_sets, feats, strict=True)):
        if not len(ls.rows):
            continue
        xs.append(np.concatenate([fx[ls.rows].astype(np.float64), ls.context], axis=1))
        nulls.append(ls.null_features())
        ys.append(ls.y)
        ms.append(ls.mask)
        seeds.append(np.full(len(ls.rows), ls.seed, dtype=np.int64))
        blocks.append(np.full(len(ls.rows), b, dtype=np.int64))
    if not xs:
        return _Pool(*(np.zeros((0, 0)) for _ in range(4)), np.zeros(0, int), np.zeros(0, int))
    return _Pool(*(np.concatenate(a) for a in (xs, nulls, ys, ms, seeds, blocks)))


def _subsample(pool: _Pool, cap: int, rng) -> _Pool:
    if len(pool) <= cap:
        return pool
    return pool.take(np.sort(rng.choice(len(pool), size=cap, replace=False)))


def _shuffle_perm(pool: _Pool, rng, mode: str = "traces") -> np.ndarray:
    """Row index each row takes its label from, for the label-shuffled control.

    ``traces`` (default): every train trace gets the label sequence of another trace (aligned
    by step, wrapped to its length): the labels keep their own temporal structure and per-trace
    level but lose every link to the state. ``within``: labels shuffled inside each trace; this
    keeps the between-trace association (a state level that predicts a trace's failure rate),
    so it is a stricter control that also rejects trace-level signals."""
    blocks = np.unique(pool.block)
    perm = np.arange(len(pool))
    rows = {int(b): np.flatnonzero(pool.block == b) for b in blocks}
    if mode == "within":
        for r in rows.values():
            perm[r] = rng.permutation(r)
        return perm
    other = rng.permutation(blocks)
    for b, o in zip(blocks, other, strict=True):
        src, dst = rows[int(o)], rows[int(b)]
        perm[dst] = src[np.arange(len(dst)) % len(src)]
    return perm


# --------------------------------------------------------------------------------------------
# results


@dataclass
class Result:
    family: str
    extractor: str
    verdict: str
    reason: str
    n_train_rows: int = 0
    n_test_rows: int = 0
    n_train_seeds: int = 0
    n_test_seeds: int = 0
    loss_probe: float = math.nan
    loss_const: float = math.nan
    loss_step: float = math.nan
    shuffle_p5: float = math.nan
    shuffle_p50: float = math.nan
    shuffle_p95: float = math.nan
    skill_const: float = math.nan
    skill_step: float = math.nan
    skill_best_null: float = math.nan
    boot_lower: float = math.nan  # lower end of the one-sided 95% interval of the skill
    boot_lo95: float = math.nan  # two-sided 95% percentile interval
    boot_hi95: float = math.nan
    model: str = ""
    margin: float = DEFAULT_MARGIN
    balance: dict | None = None

    def as_dict(self) -> dict:
        """JSON-clean (NaN becomes null)."""
        return {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in asdict(self).items()
        }


def check_split(train_traces, heldout_traces) -> None:
    """Raise ValueError when a seed appears on both sides."""
    both = {t.seed for t in train_traces} & {t.seed for t in heldout_traces}
    if both:
        raise ValueError(f"train and held-out traces share seeds {sorted(both)}")


def _skill(loss: float, null: float) -> float:
    return 1.0 - loss / max(null, 1e-12)


def _pair_rng(seed: int, family: str, extractor: str):
    return np.random.default_rng(
        [seed, zlib.crc32(family.encode()), zlib.crc32(extractor.encode())]
    )


def _prior_pred(y: np.ndarray, n: int, n_classes: int) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    present = np.flatnonzero(counts)
    p = counts[present] / counts.sum()
    return _expand(np.tile(p, (n, 1)), present, n_classes)


def _evaluate(
    fam: L.Family,
    ext: str,
    tr: _Pool,
    te: _Pool,
    classes: tuple[str, ...],
    rng,
    cfg: dict,
) -> Result:
    kind = fam.kind
    n_classes = len(classes) or None
    r = Result(
        fam.name,
        ext,
        "NO-SIGNAL",
        "",
        len(tr),
        len(te),
        len(np.unique(tr.seed)),
        len(np.unique(te.seed)),
        margin=cfg["margin"],
    )
    if kind == "regress":
        mask_tr = tr.mask
        cnt = np.maximum(mask_tr.sum(0), 1)
        mu = np.where(mask_tr, tr.y, 0.0).sum(0) / cnt
        sd = np.sqrt((np.where(mask_tr, tr.y - mu, 0.0) ** 2).sum(0) / cnt)
        keep = sd > 1e-9
        ytr = ((tr.y - mu) / np.where(keep, sd, 1.0))[:, keep]
        yte = ((te.y - mu) / np.where(keep, sd, 1.0))[:, keep]
        mtr, mte = tr.mask[:, keep], te.mask[:, keep]
    else:
        ytr, yte = tr.y, te.y
        mtr, mte = np.ones(len(tr), bool), np.ones(len(te), bool)
        r.balance = {c: int((tr.y == j).sum()) for j, c in enumerate(classes)}

    def fit_best(xtr, xte, y, m):
        spec = select_probe(xtr, y, m, tr.seed, kind, rng, n_classes)
        pred = fit_probe(xtr, y, m, kind, spec, rng, n_classes)
        return spec, pred, _row_loss(kind, pred.predict(xte), yte, mte)

    spec, _, rl_probe = fit_best(tr.x, te.x, ytr, mtr)
    _, _, rl_step = fit_best(tr.null, te.null, ytr, mtr)
    if kind == "regress":
        rl_const = _row_loss(kind, np.zeros_like(yte), yte, mte)
    else:
        rl_const = _row_loss(kind, _prior_pred(ytr, len(te), n_classes), yte, mte)
    r.model = spec.name
    r.loss_probe, r.loss_const, r.loss_step = (
        float(a.mean()) for a in (rl_probe, rl_const, rl_step)
    )
    r.skill_const = _skill(r.loss_probe, r.loss_const)
    r.skill_step = _skill(r.loss_probe, r.loss_step)
    null_name, rl_null = (
        ("constant", rl_const) if r.loss_const <= r.loss_step else ("step-index", rl_step)
    )
    r.skill_best_null = _skill(r.loss_probe, float(rl_null.mean()))

    shuffled = []
    for _ in range(cfg["n_shuffle"]):
        perm = _shuffle_perm(tr, rng, cfg["shuffle"])
        pred = fit_probe(tr.x, ytr[perm], mtr[perm], kind, spec, rng, n_classes)
        shuffled.append(float(_row_loss(kind, pred.predict(te.x), yte, mte).mean()))
    r.shuffle_p5, r.shuffle_p50, r.shuffle_p95 = (
        float(q) for q in np.percentile(shuffled, [5, 50, 95])
    )

    seeds, inv = np.unique(te.seed, return_inverse=True)
    num = np.bincount(inv, weights=rl_probe, minlength=len(seeds))
    den = np.bincount(inv, weights=rl_null, minlength=len(seeds))
    draw = rng.integers(0, len(seeds), size=(cfg["n_boot"], len(seeds)))
    boot = 1.0 - num[draw].sum(1) / np.maximum(den[draw].sum(1), 1e-12)
    r.boot_lower = float(np.percentile(boot, 5))
    r.boot_lo95, r.boot_hi95 = (float(q) for q in np.percentile(boot, [2.5, 97.5]))

    fails = []
    if math.isnan(r.skill_best_null) or r.skill_best_null <= cfg["margin"]:
        fails.append(
            f"skill {r.skill_best_null:.3f} <= margin {cfg['margin']} vs the {null_name} null"
        )
    if math.isnan(r.boot_lower) or r.boot_lower <= 0:
        fails.append(f"bootstrap lower bound {r.boot_lower:.3f} <= 0")
    if math.isnan(r.loss_probe) or math.isnan(r.shuffle_p5) or r.loss_probe >= r.shuffle_p5:
        fails.append(f"probe loss {r.loss_probe:.3f} not under the shuffle p5 {r.shuffle_p5:.3f}")
    if fails:
        r.reason = "; ".join(fails)
    else:
        r.verdict = "SIGNAL"
        r.reason = f"skill {r.skill_best_null:.3f} vs the {null_name} null ({spec.name} probe)"
    return r


def _insufficient(r: Result, why: str) -> Result:
    r.verdict, r.reason = "INSUFFICIENT", why
    return r


def _check_eligibility(
    r: Result,
    *,
    n_held: int,
    deg: bool,
    why: str,
    n_tr_seeds: int,
    n_te_seeds: int,
    n_tr: int,
    n_te: int,
    min_rows: int,
) -> Result | None:
    if n_held < MIN_HELDOUT_SEEDS:
        return _insufficient(r, f"fewer than {MIN_HELDOUT_SEEDS} held-out seeds ({n_held})")
    if deg:
        r.verdict, r.reason = "DEGENERATE", why
        return r
    if n_tr_seeds < MIN_TRAIN_SEEDS:
        return _insufficient(r, f"fewer than {MIN_TRAIN_SEEDS} train seeds ({n_tr_seeds})")
    if n_te_seeds < MIN_HELDOUT_SEEDS:
        return _insufficient(
            r, f"fewer than {MIN_HELDOUT_SEEDS} held-out seeds with rows ({n_te_seeds})"
        )
    if n_tr < min_rows or n_te < min_rows:
        return _insufficient(r, f"{n_tr} train / {n_te} test rows, under min_rows {min_rows}")
    return None


def signal_table(
    train_traces,
    heldout_traces,
    families=None,
    extractors=None,
    seed: int = 0,
    *,
    margin: float = DEFAULT_MARGIN,
    min_rows: int = 200,
    n_shuffle: int = 20,
    n_boot: int = 2000,
    max_train_rows: int = 3000,
    max_test_rows: int = 6000,
    shuffle: str = "traces",
) -> list[Result]:
    """One Result per (family, extractor) pair, families outermost. `families` / `extractors`
    are names (default: all registered). Raises ValueError if the seed sets overlap."""
    train_traces, heldout_traces = list(train_traces), list(heldout_traces)
    check_split(train_traces, heldout_traces)
    fams = [L.FAMILIES[f] for f in (families or L.FAMILIES)]
    exts = [F.EXTRACTORS[e] for e in (extractors or F.EXTRACTORS)]
    if shuffle not in ("traces", "within"):
        raise ValueError(f"shuffle must be 'traces' or 'within', not {shuffle!r}")
    cfg = {"margin": margin, "n_shuffle": n_shuffle, "n_boot": n_boot, "shuffle": shuffle}
    n_held = len({t.seed for t in heldout_traces})
    label_cache: dict = {}
    feat_cache: dict = {}

    def cached(cache, key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    def labels_of(fam, traces):
        return [
            cached(label_cache, (fam.name, t.dir), lambda t=t: L.compute(fam, t)) for t in traces
        ]

    def feats_of(ext, traces):
        return [cached(feat_cache, (ext.name, t.dir), lambda t=t: ext.extract(t)) for t in traces]

    out: list[Result] = []
    for fam in fams:
        ls_tr, ls_te = labels_of(fam, train_traces), labels_of(fam, heldout_traces)
        classes = next((ls.classes for ls in ls_tr + ls_te if ls.classes), ())
        deg, why = L.corpus_check(ls_tr)
        n_tr_seeds = len({ls.seed for ls in ls_tr if len(ls.rows)})
        n_te_seeds = len({ls.seed for ls in ls_te if len(ls.rows)})
        n_tr = sum(len(ls.rows) for ls in ls_tr)
        n_te = sum(len(ls.rows) for ls in ls_te)
        for ext in exts:
            r = Result(
                fam.name,
                ext.name,
                "NO-SIGNAL",
                "",
                n_tr,
                n_te,
                n_tr_seeds,
                n_te_seeds,
                margin=margin,
            )
            short = _check_eligibility(
                r,
                n_held=n_held,
                deg=deg,
                why=why,
                n_tr_seeds=n_tr_seeds,
                n_te_seeds=n_te_seeds,
                n_tr=n_tr,
                n_te=n_te,
                min_rows=min_rows,
            )
            if short is not None:
                out.append(short)
                continue
            rng = _pair_rng(seed, fam.name, ext.name)
            tr = _subsample(_pool(ls_tr, feats_of(ext, train_traces)), max_train_rows, rng)
            te = _subsample(_pool(ls_te, feats_of(ext, heldout_traces)), max_test_rows, rng)
            res = _evaluate(fam, ext.name, tr, te, classes, rng, cfg)
            res.n_train_rows, res.n_test_rows = n_tr, n_te
            out.append(res)
    return out


def passing(table: list[Result]) -> list[tuple[str, str]]:
    """The (family, extractor) pairs with verdict SIGNAL: an epoch may train on these only."""
    return [(r.family, r.extractor) for r in table if r.verdict == "SIGNAL"]


_COLS = (
    ("family", 21, "<"),
    ("extractor", 13, "<"),
    ("rows tr/te", 11, ">"),
    ("seeds", 5, ">"),
    ("probe", 7, ">"),
    ("const", 7, ">"),
    ("step", 7, ">"),
    ("shuf p5", 7, ">"),
    ("skill", 7, ">"),
    ("boot lo", 7, ">"),
    ("model", 6, "<"),
    ("verdict", 12, "<"),
    ("reason", 44, "<"),
)


def format_table(table: list[Result]) -> str:
    """A fixed-width text table (one line per pair), for logs and docs."""

    def num(x: float) -> str:
        return "-" if not math.isfinite(x) else f"{x:.3f}"

    lines = [" ".join(f"{h:{a}{w}}" for h, w, a in _COLS), " ".join("-" * w for _, w, _ in _COLS)]
    for r in table:
        cells = (
            r.family,
            r.extractor,
            f"{r.n_train_rows}/{r.n_test_rows}",
            f"{r.n_train_seeds}/{r.n_test_seeds}",
            num(r.loss_probe),
            num(r.loss_const),
            num(r.loss_step),
            num(r.shuffle_p5),
            num(r.skill_best_null),
            num(r.boot_lower),
            r.model or "-",
            r.verdict,
            r.reason,
        )
        lines.append(
            " ".join(f"{str(c)[:w]:{a}{w}}" for c, (_, w, a) in zip(cells, _COLS, strict=True))
        )
    n_sig = len(passing(table))
    lines.append(f"# {n_sig} of {len(table)} pairs have a signal on held-out seeds")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# command line


def load_traces(root) -> list[Trace]:
    """Every trace directory under `root` (or `root` itself). The path must lie inside the
    checkout, the working directory or the scratch tree."""
    d = confined(root, SCRATCH_ROOT)
    if (d / "header.json").exists():
        return [Trace.open(d)]
    return [Trace.open(p) for p in sorted(d.iterdir()) if (p / "header.json").exists()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m az.traces.signal", description=__doc__)
    ap.add_argument("--train", nargs="+", required=True, help="directories of train traces")
    ap.add_argument("--heldout", nargs="+", required=True, help="directories of held-out traces")
    ap.add_argument("--families", nargs="*", help="default: all")
    ap.add_argument("--extractors", nargs="*", help="default: all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="write the table as JSON here")
    args = ap.parse_args(argv)
    train = [t for root in args.train for t in load_traces(root)]
    held = [t for root in args.heldout for t in load_traces(root)]
    out = confined(args.out, SCRATCH_ROOT) if args.out else None
    try:
        table = signal_table(train, held, args.families or None, args.extractors or None, args.seed)
    except ValueError as exc:
        print(f"unusable split: {exc}", file=sys.stderr)
        return 2
    print(format_table(table))
    if out is not None:
        Path(out).write_text(json.dumps([r.as_dict() for r in table], indent=1))
    return 0 if passing(table) else 1


if __name__ == "__main__":
    sys.exit(main())
