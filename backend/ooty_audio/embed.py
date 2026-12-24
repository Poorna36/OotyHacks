"""Recordings → 5-second windows → features from the frozen Perch 2.0 network."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ooty_audio import field

# ONNX Runtime reports its use to its maker unless this is set before it loads. Nothing may leave this computer.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

WEATHER_AND_MACHINES = (
    "Rain Raindrop Wind Thunder Thunderstorm Water Stream Ocean Waves_and_surf Engine Idling Vehicle Car "
    "Car_passing_by Truck Bus Motorcycle Train Rail_transport Aircraft Fixed-wing_aircraft_and_airplane Fire Crackle "
    "Traffic_noise_and_roadway_noise Mechanical_fan Power_tool Drill Sawing Siren Knock Walk_and_footsteps Tools"
).split()
VOICE = "Speech Human_voice Conversation Male_speech_and_man_speaking Female_speech_and_woman_speaking".split()

BATCH = 100  # recordings per saved part


def decode(source: Path | bytes, rate: int, seconds: float) -> np.ndarray:
    """Any sound file as mono samples. Only local input is allowed, whatever the file itself points to."""
    raw = isinstance(source, bytes)
    r = subprocess.run(  # noqa: S603
        ["ffmpeg", "-v", "error", *([] if raw else ["-nostdin"]), "-protocol_whitelist", "file,pipe", "-i",  # noqa: S607
         "pipe:0" if raw else str(source), "-vn", "-t", str(seconds), "-ac", "1", "-ar", str(rate), "-f", "f32le",
         "pipe:1"],
        input=source if raw else None, capture_output=True, timeout=60, check=False,
    )  # fmt: skip
    a = np.frombuffer(r.stdout[: len(r.stdout) // 4 * 4], np.float32)
    if not len(a):
        raise ValueError("no sound could be read")
    return np.nan_to_num(a, posinf=0.0, neginf=0.0)


def windows(a: np.ndarray, size: int, most: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows side by side; a short sound sits in the middle of silence, a remainder over 1/5 gets its own window."""
    if len(a) <= size:
        out = np.zeros((1, size), np.float32)
        out[0, (size - len(a)) // 2 :][: len(a)] = a
        return out, np.zeros(1, int)
    start = list(range(0, len(a) - size + 1, size))
    if len(a) - start[-1] - size > size // 5:
        start.append(len(a) - size)
    start = np.array(start[:most])
    return np.stack([a[s : s + size] for s in start]).astype(np.float32), start


def loudness(w: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.sqrt((w**2).mean(1)) + 1e-6)


def level(w: np.ndarray, peak: float) -> np.ndarray:
    w = w - w.mean(1, keepdims=True)
    return (w * (peak / np.maximum(np.abs(w).max(1, keepdims=True), 1e-4))).astype(np.float32)


def add_noise(w: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """`noise` made so loud that the recording is `snr_db` louder than it."""
    pw, pn = (w**2).mean() + 1e-12, (noise**2).mean() + 1e-12
    return w + noise * np.sqrt(pw / pn / 10 ** (snr_db / 10))


class Perch:
    """The frozen network, and its own species list reduced to what the evaluation allows."""

    def __init__(self, cfg: dict, root: Path):
        import onnxruntime as ort

        e = cfg["encoder"]
        path = root / e["model"]
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != e["sha256"]:
                raise RuntimeError(f"{path.name} is not the recorded version")
        o = ort.SessionOptions()
        o.intra_op_num_threads = e["threads"]
        self.net = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        with (root / e["labels"]).open(newline="") as f:
            names = [r[0].lower() for r in csv.reader(f)][1:]
        self.e, self.known = e, [self.match(names, v[1:]) for v in cfg["known"].values()]
        hidden = {n.split()[0] for g in ("val_unknown", "test_unknown") for v in cfg[g].values() for n in v[1:]}
        mine = {i for k in self.known for i in k}
        species = [i for i, n in enumerate(names) if " " in n and "_" not in n]
        self.other = [i for i in species if i not in mine and names[i].split()[0] not in hidden]
        self.noise = [names.index(n.lower()) for n in WEATHER_AND_MACHINES]
        self.voice = [names.index(n.lower()) for n in VOICE]

    @staticmethod
    def match(names: list[str], want: list[str]) -> list[int]:
        got = [i for i, n in enumerate(names) if any(n == w or n.startswith(w + " ") for w in want)]
        if not got:
            raise ValueError(f"the network has no label for {want}")
        return got

    def __call__(self, w: np.ndarray, labels: bool = False) -> dict[str, np.ndarray]:
        """`labels`: also the logits of every species on the network's list (for family placement)."""
        out, zs = [], []
        for i in range(0, len(w), self.e["batch"]):
            x, z = self.net.run(["embedding", "label"], {"inputs": level(w[i : i + self.e["batch"]], self.e["peak"])})
            own = np.stack([z[:, k].max(1) for k in self.known], 1)
            rest = np.stack([z[:, k].max(1) for k in (self.other, self.noise, self.voice)], 1)
            out.append((x / np.linalg.norm(x, axis=1, keepdims=True), own, rest))
            zs.append(z)
        x, own, rest = (np.concatenate(v) for v in zip(*out, strict=True))
        got = {"x": x.astype(np.float16), "own": own.astype(np.float32), "rest": rest.astype(np.float32)}
        return got | {"z": np.concatenate(zs).astype(np.float32)} if labels else got


def esc50(cfg: dict, root: Path) -> pd.DataFrame:
    """The noise bank as manifest rows. Clips cut from one original stay in one fold, so in one split."""
    e = cfg["esc50"]
    with zipfile.ZipFile(root / cfg["noise"] / "esc50.zip") as z:
        names = {Path(n).name: n for n in z.namelist()}
        t = pd.read_csv(io.BytesIO(z.read(names["esc50.csv"])))
    side = {f: s for s, folds in e["folds"].items() for f in folds}
    return pd.DataFrame(
        {
            "id": "esc:" + t.filename.str.removesuffix(".wav"),
            "group": np.where(t.category.isin(e["animals"]), "esc_animal", "noise"),
            "species": t.category,
            "recordist": "esc:" + t.src_file.astype(str),
            "split": t.fold.map(side),
            "local": t.filename.map(names),
            "source": "ESC-50",
            "licence": "CC-BY-NC-3.0",
            "credit": "ESC-50, K. J. Piczak (2015); Freesound uploaders",
        }
    )


def in_order(ex: ThreadPoolExecutor, work, items, ahead: int = 24):
    """Like `map`, but never holds more than `ahead` decoded sounds in memory."""
    items, waiting = iter(items), []
    for it in items:
        waiting.append((it, ex.submit(work, it)))
        if len(waiting) >= ahead:
            first, f = waiting.pop(0)
            yield first, f
    yield from waiting


def run(cfg: dict, root: Path, m: pd.DataFrame, read, name: str, change=None, ready=None) -> dict:
    """Features of every window of the recordings in `m`, saved in parts: a stopped run goes on where it was."""
    e, folder = cfg["encoder"], root / cfg["work"] / f"parts_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    size, net, bad = e["rate"] * e["seconds"], None, {}

    def load(row):
        a = decode(read(row), e["rate"], e["seconds"] * e["most_windows"])
        w, start = windows(a, size, e["most_windows"])
        w, start = change(row, w, start) if change else (w, start)
        return w, start / e["rate"], len(a) / e["rate"]

    for at in range(0, len(m), BATCH):
        part = m.iloc[at : at + BATCH]
        dest = folder / f"{hashlib.sha256('|'.join(part.id).encode()).hexdigest()[:16]}.npz"
        if dest.exists() or (ready and not ready[at // BATCH]):
            continue
        net, got = net or Perch(cfg, root), []
        with ThreadPoolExecutor(4) as ex:
            for row, f in in_order(ex, load, part.itertuples()):
                try:
                    w, start, length = f.result()
                except (ValueError, OSError, subprocess.SubprocessError) as err:
                    bad[row.id] = str(err)[:80]
                    continue
                r = net(w)
                got.append({**r, "id": np.full(len(w), row.id), "start": start, "db": loudness(w),
                            "length": np.full(len(w), length)})  # fmt: skip
        if got:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez(tmp, **{k: np.concatenate([g[k] for g in got]) for k in got[0]})
            tmp.replace(dest)
        print(f"{name}: {min(at + BATCH, len(m))} of {len(m)} recordings", flush=True)
    files = [np.load(f) for f in sorted(folder.glob("*.npz"))]
    out = {k: np.concatenate([f[k] for f in files]) for k in files[0].files}
    np.savez(root / cfg["work"] / f"windows_{name}.npz", **out)
    return {"recordings": int(len(np.unique(out["id"]))), "windows": len(out["id"]), "unreadable": bad}


def noise_reader(cfg: dict, root: Path):
    z = zipfile.ZipFile(root / cfg["noise"] / "esc50.zip")
    return lambda row: z.read(row.local)


def noise_bank(cfg: dict, root: Path, split: str) -> np.ndarray:
    """The noise clips of one split as samples, for mixing into recordings of the same split."""
    e, m = cfg["encoder"], esc50(cfg, root)
    m, read = m[(m.group == "noise") & (m.split == split)], noise_reader(cfg, root)
    with ThreadPoolExecutor(1) as ex:  # one zip file: read it in turn
        raw = list(ex.map(read, m.itertuples()))
    with ThreadPoolExecutor(4) as ex:
        a = list(ex.map(lambda b: decode(b, e["rate"], e["seconds"]), raw))
    size = e["rate"] * e["seconds"]
    a = [np.resize(v, size) for v in a if (v**2).mean() > 1e-8]
    return np.stack(a)


def mixer(cfg: dict, root: Path, split: str, snr, most: int):
    """Adds a random noise clip of the same split to the loudest windows of a recording."""
    bank = noise_bank(cfg, root, split)

    def change(row, w, start):
        rng = np.random.default_rng(int(hashlib.sha256(f"{cfg['seed']}:{row.id}".encode()).hexdigest()[:8], 16))
        keep = np.sort(np.argsort(-loudness(w))[:most])
        db = rng.uniform(*snr) if isinstance(snr, (list, tuple)) else snr
        pick = rng.integers(0, len(bank), len(keep))
        return np.stack([add_noise(w[i], bank[j], db) for i, j in zip(keep, pick, strict=True)]), start[keep]

    return change


def planned(cfg: dict, root: Path) -> pd.DataFrame:
    """Everything on the plan, in download order, so that finished batches can be worked on during the download."""
    p = pd.read_parquet(root / cfg["work"] / "plan.parquet")
    return p[p.skipped == ""].reset_index(drop=True)


def recordings(cfg: dict, root: Path) -> pd.DataFrame:
    m = pd.read_parquet(root / cfg["work"] / "manifest.parquet")
    return m[m.error.isna() & ~m["copy"]].reset_index(drop=True)


def embed(cfg: dict, root: Path, what: str) -> dict:
    def file(row):
        return root / cfg["data"] / row.local

    if what == "noise":
        z = noise_reader(cfg, root)
        import threading

        lock = threading.Lock()

        def read(row):
            with lock:
                return z(row)

        return run(cfg, root, esc50(cfg, root), read, "noise")
    if what == "field":
        m = field.recordings(cfg, root)
        return run(cfg, root, m, lambda row: root / cfg["field"]["data"] / row.local, "field")
    m = planned(cfg, root)
    if what == "clean":
        done = (root / cfg["work"] / "manifest.parquet").exists()
        here = [
            done or all(file(r).exists() for r in m.iloc[i : i + BATCH].itertuples()) for i in range(0, len(m), BATCH)
        ]
        return run(cfg, root, m, file, "clean", ready=here)
    if what == "mixed":
        t = m[m.split == "train"].reset_index(drop=True)
        return run(cfg, root, t, file, "mixed", mixer(cfg, root, "train", cfg["mix"]["snr_db"], cfg["mix"]["windows"]))
    if what.startswith(("stress", "valnoise")):  # held-out recordings with noise clips of their own split
        side, db = ("test", what[6:]) if what.startswith("stress") else ("val", what[8:])
        t = m[(m.split == side) & (m.group == "known")].reset_index(drop=True)
        return run(cfg, root, t, file, what, mixer(cfg, root, side, float(db), cfg["encoder"]["most_windows"]))
    raise ValueError(what)
