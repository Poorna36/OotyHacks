"""The small part we train on top of the frozen network, and the rules for "not sure", "not one I know" and "noise".

A recording's label says that the animal is somewhere in it, not where. So: a first classifier is trained on every
window, windows in which it (fitted on other recordists) does not hear the animal are dropped, and it is trained again.
Answers of all windows are pooled into one per recording. Three checks then decide the outcome:
"known" gets a name; "ambiguous" is familiar but unsure; "unfamiliar" is an animal like no known species; "noise".

Order: fit on train → choose settings, then thresholds, on val → score the test recordings once.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, logit, logsumexp, softmax

BUCKETS = ("known", "ambiguous", "unfamiliar", "noise")
RIGHT_SIGNS = ("top", "lead", "near", "gap", "ours", "bio")
BIO_SIGNS = ("bio", "own_bio")
NO_ANIMAL = ("noise", "field_noise")  # clean clips of one sound, and raw field recordings without an animal
FAMILIAR_SIGNS = ("near", "gap", "ours")


@dataclass
class Bag:
    """Windows of many recordings. `rec` says to which row of the manifest a window belongs."""

    x: np.ndarray
    own: np.ndarray  # the frozen network's scores for the known species
    rest: np.ndarray  # its best score for: any other species, weather or machines, a human voice
    rec: np.ndarray
    n: int

    def take(self, keep: np.ndarray) -> Bag:
        """The recordings in `keep` (row numbers), renumbered in that order."""
        new = np.full(self.n, -1)
        new[keep] = np.arange(len(keep))
        w = new[self.rec] >= 0
        return Bag(self.x[w], self.own[w], self.rest[w], new[self.rec[w]], len(keep))

    def best(self, v: np.ndarray) -> np.ndarray:
        out = np.full((self.n, *v.shape[1:]), -np.inf)
        np.maximum.at(out, self.rec, v)
        return out

    def pool(self, v: np.ndarray, sharp: float) -> np.ndarray:
        """Average over windows, or a soft maximum when `sharp` is above 0."""
        count = np.bincount(self.rec, minlength=self.n)[:, None]
        if sharp == 0:
            return np.stack([np.bincount(self.rec, c, self.n) for c in v.T], 1) / count
        top = self.best(v)
        s = np.exp(sharp * (v - top[self.rec]))
        return top + np.log(np.stack([np.bincount(self.rec, c, self.n) for c in s.T], 1) / count) / sharp


@dataclass
class Check:
    """Logistic regression on a few standardised signals."""

    mean: np.ndarray
    sd: np.ndarray
    coef: np.ndarray
    bias: float

    def __call__(self, s: np.ndarray) -> np.ndarray:
        return expit(((s - self.mean) / self.sd) @ self.coef + self.bias)

    @classmethod
    def fit(cls, s: np.ndarray, y: np.ndarray) -> Check:
        mean, sd = s.mean(0), s.std(0) + 1e-9
        m = logistic((s - mean) / sd, y.astype(int), 1.0, 2000)
        return cls(mean, sd, m.coef_[0], float(m.intercept_[0]))

    def pack(self) -> np.ndarray:
        return np.stack([self.mean, self.sd, self.coef, np.full_like(self.mean, self.bias)])

    @classmethod
    def unpack(cls, a: np.ndarray) -> Check:
        return cls(a[0], a[1], a[2], float(a[3, 0]))


@dataclass
class Head:
    classes: list[str]
    weight: np.ndarray  # features × (known species, another animal, noise)
    bias: np.ndarray
    centre: np.ndarray  # average sound of each known species
    blend: float = 0.0
    sharp: float = 0.0
    temperature: float = 1.0
    is_right: np.ndarray = field(default_factory=lambda: np.zeros((4, len(RIGHT_SIGNS))))
    is_bio: np.ndarray = field(default_factory=lambda: np.zeros((4, len(BIO_SIGNS))))
    is_familiar: np.ndarray = field(default_factory=lambda: np.zeros((4, len(FAMILIAR_SIGNS))))
    name_at: float = 0.5
    bio_at: float = 0.5
    familiar_at: float = 0.5

    def scores(self, b: Bag) -> np.ndarray:
        """One row of species scores per recording, before the temperature."""
        k = len(self.classes)
        z = log_softmax(b.x @ self.weight + self.bias, axis=1)
        return b.pool(z, self.sharp)[:, :k] + self.blend * b.pool(b.own, self.sharp)

    def species(self, b: Bag) -> np.ndarray:
        return softmax(self.scores(b) / self.temperature, axis=1)

    def signs(self, b: Bag) -> pd.DataFrame:
        k, at = len(self.classes), np.arange(b.n)
        z = self.scores(b) / self.temperature
        order, pred, p = np.sort(z, axis=1), z.argmax(1), softmax(z, axis=1)
        lp = log_softmax(b.x @ self.weight + self.bias, axis=1)
        not_noise = logsumexp(lp[:, :-1], axis=1) - lp[:, -1]
        every = softmax(b.pool(lp, self.sharp), axis=1)
        odds = lambda q: logit(np.clip(q, 1e-4, 1 - 1e-4))  # noqa: E731
        species = np.maximum(b.own.max(1), b.rest[:, 0])
        return pd.DataFrame(
            {
                "closest": pred,
                "probability": p.max(1),
                "top": odds(p.max(1)),
                "lead": order[:, -1] - order[:, -2],
                "near": b.best(b.x @ self.centre.T)[at, pred],
                "gap": b.best(b.own).max(1) - b.best(b.rest[:, 0]),
                "ours": odds(every[:, :k].sum(1) / every[:, : k + 1].sum(1)),
                "bio": np.clip(b.best(not_noise), -12, 12),
                "own_bio": b.best(species - b.rest[:, 1]),
            }
        )

    def decide(self, b: Bag) -> pd.DataFrame:
        s = self.signs(b)
        s["right"] = Check.unpack(self.is_right)(s[list(RIGHT_SIGNS)].to_numpy())
        s["alive"] = Check.unpack(self.is_bio)(s[list(BIO_SIGNS)].to_numpy())
        s["familiarity"] = Check.unpack(self.is_familiar)(s[list(FAMILIAR_SIGNS)].to_numpy())
        bucket = np.where(s.familiarity >= self.familiar_at, "ambiguous", "unfamiliar")
        bucket = np.where(s.right >= self.name_at, "known", bucket)
        s["bucket"] = np.where(s.alive < self.bio_at, "noise", bucket)
        s["closest"] = np.array(self.classes)[s.closest]
        return s

    def save(self, path: Path) -> None:
        np.savez(path, **{f.name: np.asarray(getattr(self, f.name)) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> Head:
        d = np.load(path)
        v = {k: (float(d[k]) if d[k].ndim == 0 else d[k]) for k in d.files}
        return cls(**{**v, "classes": [str(c) for c in d["classes"]]})


def logistic(x: np.ndarray, y: np.ndarray, c: float, steps: int, weight: np.ndarray | None = None):
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # newer versions rename C
        return LogisticRegression(C=c, max_iter=steps).fit(x, y, sample_weight=weight)


def fit_linear(x: np.ndarray, y: np.ndarray, rec: np.ndarray, n: int, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Every recording counts the same however long it is, and every class the same however common it is."""
    _, at, count = np.unique(rec, return_inverse=True, return_counts=True)
    w = 1.0 / count[at]
    total = np.bincount(y, w, n)
    if (total == 0).any():
        raise ValueError("a class has no training recordings")
    w /= total[y]
    m = logistic(x, y, c, 600, w * len(count) / w.sum())  # weights add up to the number of recordings
    return m.coef_.T, m.intercept_


def folds_by(group: np.ndarray, folds: int, seed: int = 0) -> np.ndarray:
    names = np.unique(group)
    return pd.Series(np.random.default_rng(seed).permutation(len(names)) % folds, index=names)[group].to_numpy()


def windows_with_the_animal(x, y, rec, who, n: int, c: float, keep: float) -> np.ndarray:
    """Windows whose own label is likely, judged by a classifier that has not heard their recordist."""
    fold, own = folds_by(who, 3), np.zeros(len(y))
    for f in range(3):
        a, b = fold != f, fold == f
        w, bias = fit_linear(x[a], y[a], rec[a], n, c)
        own[b] = softmax(x[b] @ w + bias, axis=1)[np.arange(b.sum()), y[b]]
    top = pd.Series(own).groupby(rec).transform("max").to_numpy()
    return (own >= keep * top) | (y == n - 1)  # noise clips have no animal to look for


def auroc(known: np.ndarray, unknown: np.ndarray) -> float | None:
    from scipy.stats import rankdata

    if not len(known) or not len(unknown):
        return None
    r = rankdata(np.concatenate([known, unknown]))[: len(known)].sum()
    return float((r - len(known) * (len(known) + 1) / 2) / (len(known) * len(unknown)))


def nll(z: np.ndarray, y: np.ndarray) -> float:
    return float(-log_softmax(z, axis=1)[np.arange(len(y)), y].mean())


def calibration_error(p: np.ndarray, right: np.ndarray, bins: int = 10) -> float:
    b = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(p[b == i].mean() - right[b == i].mean()) * (b == i).mean() for i in np.unique(b)))


def held_out(s: np.ndarray, y: np.ndarray, group: np.ndarray, folds: int = 5) -> np.ndarray:
    """Check scores for recordists that this fit of the check has not seen: honest input for a threshold."""
    fold, out = folds_by(group, folds), np.zeros(len(y))
    for f in range(folds):
        out[fold == f] = Check.fit(s[fold != f], y[fold != f])(s[fold == f])
    return out


def lowest_cut(score: np.ndarray, right: np.ndarray, wanted: float, least: int = 40) -> float:
    """The lowest threshold from which on the share of right names stays at or above the wanted share."""
    order = np.argsort(-score)
    share = np.cumsum(right[order]) / np.arange(1, len(order) + 1)
    good = np.flatnonzero(share >= wanted)
    good = good[good >= least - 1]
    return float(score[order][good[-1]]) if len(good) else 1.01


def is_group(m: pd.DataFrame, split: str, *groups: str) -> np.ndarray:
    return (m.group.isin(groups) & (m.split == split)).to_numpy()


def train(m: pd.DataFrame, b: Bag, extra: Bag | None, classes: list[str], cfg: dict) -> tuple[Head, dict]:
    """Sees train and val only. `extra` holds the training recordings with noise added."""
    rule, k = cfg["rules"], len(classes)
    label = m.species.map({c: i for i, c in enumerate(classes)}).fillna(k).to_numpy(int)
    label[m.group.isin(NO_ANIMAL).to_numpy()] = k + 1
    skip = m.species.isin(cfg["esc50"]["could_be_known"]).to_numpy() & (m.group == "esc_animal").to_numpy()
    field = ("field_noise", "field_animal")
    fit_on = is_group(m, "train", "known", "other", "birds", "esc_animal", "noise", *field) & ~skip
    bags = [b] if extra is None else [b, extra]
    use = [fit_on[g.rec] for g in bags]
    x = np.concatenate([g.x[u] for g, u in zip(bags, use, strict=True)]).astype(np.float32)
    # a noisy copy is its own recording: it must not outvote the windows of the original
    rec = np.concatenate([g.rec[u] + i * len(m) for i, (g, u) in enumerate(zip(bags, use, strict=True))])
    y, who = label[rec % len(m)], m.recordist.astype(str).to_numpy()[rec % len(m)]
    keep = windows_with_the_animal(x, y, rec, who, k + 2, 30, rule["keep_window"]) if rule["keep_window"] else y >= 0
    x, y, rec = x[keep], y[keep], rec[keep]
    centre = np.stack([x[y == i].mean(0) for i in range(k)])
    centre /= np.linalg.norm(centre, axis=1, keepdims=True)
    va = np.flatnonzero(is_group(m, "val", "known"))
    vb, vy, tried, best = b.take(va), label[va], [], None
    for c in rule["try_c"]:
        w, bias = fit_linear(x, y, rec, k + 2, c)
        for sharp in rule["try_sharpness"]:
            for blend in rule["try_blend"]:
                h = Head(classes, w, bias, centre, blend, sharp)
                z = h.scores(vb)
                h.temperature = float(
                    minimize_scalar(lambda t, z=z: nll(z / t, vy), bounds=(0.05, 20), method="bounded").x
                )
                loss, right = nll(z / h.temperature, vy), float((z.argmax(1) == vy).mean())
                tried.append({"c": c, "sharpness": sharp, "blend": blend, "val_right": right, "val_loss": loss})
                if best is None or loss < best[0]:
                    best = (loss, h)
    h = best[1]
    # noise or animal: judged with animals from the noise clips' own collection too, or the check would only learn to
    # tell the two collections apart. The cut is the lowest one that still rejects the wanted share of noise, both of
    # the clean clips and of the raw field recordings.
    gate = np.flatnonzero(is_group(m, "val", "known", "val_unknown", "esc_animal", "noise", *field))
    v = m.iloc[gate]
    living = (~v.group.isin(NO_ANIMAL)).to_numpy()
    signs = h.signs(b.take(gate))[list(BIO_SIGNS)].to_numpy()
    h.is_bio = Check.fit(signs, living).pack()
    alive_all = held_out(signs, living, v.recordist.astype(str).to_numpy())
    empty = [alive_all[(v.group == g).to_numpy()] for g in NO_ANIMAL]
    h.bio_at = max(float(np.quantile(e, rule["noise_rejected"], method="higher")) for e in empty if len(e)) + 1e-9
    same = (v.group == "esc_animal").to_numpy()
    val = np.flatnonzero(is_group(m, "val", "known", "val_unknown", "noise"))
    alive = pd.Series(alive_all, index=gate)[val].to_numpy()
    s, v = h.signs(b.take(val)), m.iloc[val]
    animal, mine = (v.group != "noise").to_numpy(), (v.group == "known").to_numpy()
    right, group = mine & (s.closest.to_numpy() == label[val]), v.recordist.astype(str).to_numpy()
    sf, sr = (s[list(n)].to_numpy() for n in (FAMILIAR_SIGNS, RIGHT_SIGNS))
    h.is_right = Check.fit(sr, right).pack()
    h.is_familiar = Check.fit(sf[animal], mine[animal]).pack()
    fam = held_out(sf[animal], mine[animal], group[animal])
    steps = np.unique(fam)
    kept = np.array([(fam[mine[animal]] >= t).mean() + (fam[~mine[animal]] < t).mean() for t in steps])
    h.familiar_at = float(steps[int(kept.argmax())])
    ok, sure = alive >= h.bio_at, held_out(sr, right, group)
    h.name_at = lowest_cut(sure[ok], right[ok], rule["right_when_named"])
    trade = []
    for wanted in (0.90, 0.925, 0.95, 0.975):
        cut = lowest_cut(sure[ok], right[ok], wanted)
        called = ok & (sure >= cut)
        named, wrong = float(called[mine].mean()), float(called[animal & ~mine].mean())
        trade.append({"right_when_named": wanted, "cut": cut, "known_named": named, "unknown_named": wrong})
    info = {
        "tried_on_val": tried,
        "training_windows": {"kept": int(keep.sum()), "dropped": int((~keep).sum())},
        "val_unknown_auroc": auroc(fam[mine[animal]], fam[~mine[animal]]),
        "val_noise_auroc": auroc(alive[animal], alive[~animal]),
        "val_noise_auroc_same_collection": auroc(alive_all[same], alive_all[~living]),
        "val_trade_off": trade,
    }
    return h, info


def measure(m: pd.DataFrame, b: Bag, h: Head, split: str) -> dict:
    """Every recording of the split counts."""
    kn_g, un_g = "known", "val_unknown" if split == "val" else "test_unknown"
    use = np.flatnonzero(is_group(m, split, kn_g, un_g, "noise", "esc_animal"))
    m, b = m.iloc[use].reset_index(drop=True), b.take(use)
    d, p = h.decide(b), h.species(b)
    kn, un, no, ea = ((m.group == g).to_numpy() for g in (kn_g, un_g, "noise", "esc_animal"))
    truth, bucket = m.species.to_numpy(), d.bucket.to_numpy()
    right, called = d.closest.to_numpy() == truth, bucket == "known"
    top3 = (np.array(h.classes)[np.argsort(-p, axis=1)[:, :3]] == truth[:, None]).any(1)
    who = pd.DataFrame({"c": m.recordist[kn], "r": right[kn], "n": called[kn], "nr": (called & right)[kn]})
    who = who.assign(one=1).groupby("c")[["r", "one", "nr", "n"]].sum().to_numpy()
    boot = who[np.random.default_rng(0).integers(0, len(who), (3000, len(who)))].sum(1)
    ci = lambda i, j: [float(v) for v in np.percentile(boot[:, i] / np.maximum(boot[:, j], 1), [2.5, 97.5])]  # noqa: E731
    share = lambda k: {q: float((bucket[k] == q).mean()) for q in BUCKETS} if k.any() else None  # noqa: E731
    mean = lambda v: float(v.mean()) if len(v) else None  # noqa: E731
    recall = {c: [int((kn & (truth == c)).sum()), mean(right[kn & (truth == c)])] for c in h.classes}
    fam = d.familiarity.to_numpy()

    def unknown(k: np.ndarray) -> dict:
        return {
            "recordings": int(k.sum()),
            "auroc": auroc(fam[kn], fam[k]),
            "wrongly_named": mean(called[k]),
            "buckets": share(k),
        }

    far = m.far.fillna(False).to_numpy(bool)
    out = {
        "known": {
            "recordings": int(kn.sum()),
            "recordists": len(who),
            "best_guess_right": mean(right[kn]),
            "best_guess_right_95ci": ci(0, 1),
            "best_guess_right_class_average": float(np.mean([v for _, v in recall.values() if v is not None])),
            "right_in_best_three": mean(top3[kn]),
            "named_and_right": mean((called & right)[kn]),
            "right_when_named": mean(right[kn & called]),
            "right_when_named_95ci": ci(2, 3),
            "in_candidates_when_ambiguous": mean(top3[kn & (bucket == "ambiguous")]),
            "buckets": share(kn),
            "by_species": recall,
        },
        "unknown": {
            **unknown(un),
            "wrongly_named_by_species": {
                s: [int((un & (truth == s)).sum()), mean(called[un & (truth == s)])] for s in sorted(set(truth[un]))
            },
        },
        "noise": {
            "recordings": int(no.sum()),
            "rejected": mean(bucket[no] == "noise"),
            "given_a_name": mean(called[no]),
            "buckets": share(no),
            "auroc": auroc(d.alive.to_numpy()[kn | un], d.alive.to_numpy()[no]),
        },
        # the same collection as the noise clips: if these were called noise, the model would know the collection only
        "animals_from_the_noise_collection": {
            "recordings": int(ea.sum()),
            "called_noise": mean(bucket[ea] == "noise"),
            "auroc": auroc(d.alive.to_numpy()[ea], d.alive.to_numpy()[no]),
        },
        "right_when_named_all_recordings": mean((right & kn)[called]),
        "calibration_error": calibration_error(d.right.to_numpy()[~ea], (right & kn)[~ea]),
    }
    if split == "test":
        out["unknown_near"], out["unknown_far"] = unknown(un & ~far), unknown(un & far)
        new = m.new.fillna(False).to_numpy(bool)
        out["newer_than_the_frozen_network"] = {
            "known": int((kn & new).sum()),
            "best_guess_right": mean(right[kn & new]),
            "right_when_named": mean(right[kn & new & called]),
            "unknown": int((un & new).sum()),
            "unknown_auroc": auroc(fam[kn & new], fam[un & new]),
            "unknown_wrongly_named": mean(called[un & new]),
        }
    return out


def field_check(m: pd.DataFrame, b: Bag, h: Head, split: str) -> dict:
    """Raw field recordings: are the ones without an animal called noise, and the ones with an animal kept?"""
    out = {}
    for place, at in m[m.split == split].groupby(m.recordist.str.split(":").str[0]).groups.items():
        t, d = m.loc[at], h.decide(b.take(np.asarray(at)))
        noise, empty = (d.bucket == "noise").to_numpy(), (t.group == "field_noise").to_numpy()
        out[place] = {
            "without_an_animal": int(empty.sum()),
            "called_noise": float(noise[empty].mean()) if empty.any() else None,
            "with_an_animal": int((~empty).sum()),
            "animal_kept": float((~noise[~empty]).mean()) if (~empty).any() else None,
            "given_a_name": int((d.bucket == "known").sum()),
            "auroc": auroc(d.alive.to_numpy()[~empty], d.alive.to_numpy()[empty]),
        }
    return out


def untrained(m: pd.DataFrame, b: Bag, classes: list[str], split: str) -> dict:
    """The starting point: the frozen network choosing among the same species by its own scores, best pooling."""
    un_g = "val_unknown" if split == "val" else "test_unknown"
    kn, un = (np.flatnonzero(is_group(m, split, g)) for g in ("known", un_g))
    out = {}
    for name, sharp in (("average", 0.0), ("clearest_window", 4.0)):
        zk, zu = (b.take(i).pool(b.take(i).own, sharp) for i in (kn, un))
        right = np.array(classes)[zk.argmax(1)] == m.species.to_numpy()[kn]
        out[name] = {"best_guess_right": float(right.mean()), "unknown_auroc": auroc(zk.max(1), zu.max(1))}
    return out
