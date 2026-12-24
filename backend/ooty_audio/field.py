"""Raw field recordings that people listened to: did the clip hold an animal or not? (`python -m ooty_audio field`)

A forest microphone mostly records nothing: silence, wind, rain, a distant plane. Short clean noise clips do not teach
that, so without these the model hears an animal in most empty minutes. They train and set the "noise or animal" part
and never add a species. Split by plot or recorder, so no microphone is on two sides:

  HearTheSpecies and BE-Ambient, German forests, 5 s clips   A. Gebhard et al. 2026, CC BY-NC-SA 4.0
  Risoux, a cold forest in France, one-minute recordings     zenodo.org/records/10701274, CC BY-SA 4.0
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

NOISE, ANIMAL = "field_noise", "field_animal"
COARSE = {"HTSforest": "hts", "BEambient": "be"}


def side(plot: str) -> str:
    n = int(hashlib.sha256(f"field:{plot}".encode()).hexdigest()[:8], 16) % 10
    return "train" if n < 5 else "val" if n < 7 else "test"


def part(url: str, a: int, b: int, agent: str) -> tuple[bytes, int]:
    """Bytes a to b of a file on the web, and the size of the whole file."""
    for k in range(8):
        try:
            ask = urllib.request.Request(url, headers={"User-Agent": agent, "Range": f"bytes={a}-{b}"})  # noqa: S310
            with urllib.request.urlopen(ask, timeout=90) as r:  # noqa: S310
                return r.read(), int(r.headers["Content-Range"].split("/")[1])
        except OSError:
            if k == 7:
                raise
            time.sleep(2 * (k + 1))
    raise OSError(url)


class WebFile(io.RawIOBase):
    """Enough of a file for `zipfile` to read the table of contents of an archive without downloading it."""

    def __init__(self, url: str, agent: str, tail: int = 2_000_000):
        self.url, self.agent, self.at = url, agent, 0
        self.size = part(url, 0, 0, agent)[1]
        self.end = part(url, max(self.size - tail, 0), self.size - 1, agent)[0]

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, to: int, whence: int = 0) -> int:
        self.at = {0: 0, 1: self.at, 2: self.size}[whence] + to
        return self.at

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.at if n < 0 else n
        skip = self.at - (self.size - len(self.end))
        out = self.end[skip : skip + n] if skip >= 0 else part(self.url, self.at, self.at + n - 1, self.agent)[0]
        self.at += len(out)
        return out


def fetch(url: str, dest: Path, agent: str, step: int = 4 << 20) -> None:
    if dest.exists():
        return
    size = part(url, 0, 0, agent)[1]
    tmp = dest.with_suffix(".part")
    with ThreadPoolExecutor(10) as ex, tmp.open("wb") as f:
        for piece, _ in ex.map(lambda a: part(url, a, min(a + step, size) - 1, agent), range(0, size, step)):
            f.write(piece)
    tmp.replace(dest)


def download(cfg: dict, root: Path) -> pd.DataFrame:
    f, agent, to = cfg["field"], cfg["user_agent"], root / cfg["field"]["data"]
    (to / "risoux").mkdir(parents=True, exist_ok=True)
    for name in COARSE:
        if not (to / name).exists():
            fetch(f"{f['coarse']}/{name}.zip/content", to / f"{name}.zip", agent)
            with zipfile.ZipFile(to / f"{name}.zip") as z:
                z.extractall(to / name)
            (to / f"{name}.zip").unlink()
    url, notes = f"{f['risoux']}/audio_recordings.zip/content", to / "risoux.csv"
    if not notes.exists():
        notes.write_bytes(part(f"{f['risoux']}/annotations.csv/content", 0, 10**8, agent)[0])
    names = sorted(r["filename"] for r in csv.DictReader(notes.open()))
    random.Random(f["seed"]).shuffle(names)
    names = [n for n in names[: f["minutes"]] if not (to / "risoux" / n).exists()]
    if names:
        inside = {Path(i.filename).name: i for i in zipfile.ZipFile(WebFile(url, agent)).infolist()}

        def one(n: str) -> None:
            i = inside[n]
            b = part(url, i.header_offset, i.header_offset + i.compress_size + 400, agent)[0]
            at = 30 + sum(struct.unpack("<HH", b[26:30]))
            raw = zlib.decompressobj(-15).decompress(b[at : at + i.compress_size])
            if zlib.crc32(raw) != i.CRC:
                raise OSError(f"{n}: damaged download")
            tmp = to / "risoux" / (n + ".part")
            tmp.write_bytes(raw)
            tmp.replace(to / "risoux" / n)

        with ThreadPoolExecutor(10) as ex:
            list(ex.map(one, (n for n in names if n in inside)))
    m = manifest(cfg, root)
    m.to_parquet(root / cfg["work"] / "field.parquet")
    return m


def manifest(cfg: dict, root: Path) -> pd.DataFrame:
    """The clips on disk, with what people heard, as rows like those of the other recordings."""
    f, to, rows = cfg["field"], root / cfg["field"]["data"], []
    where = {}  # clip → the plot it was recorded on
    for t in (to / "HTSforest/default").glob("*/snippet_info_annotated.csv"):
        for r in pd.read_csv(t, on_bad_lines="skip", engine="python").itertuples():
            where[f"{t.parent.name}/{r.snippet_file2}"] = str(r.file_origin).split("/")[0]
    for name, short in COARSE.items():
        for s in ("train", "dev", "test"):
            for r in pd.read_csv(to / name / f"{s}.csv").itertuples():
                plot = where.get(r.filename) if short == "hts" else str(r.plot)
                split = side(str(plot)) if short == "hts" else "train"
                rows.append((f"{name}/default/{r.filename}", f"{short}:{plot}", split, bool(r.Bio), plot))
    for r in csv.DictReader((to / "risoux.csv").open()):
        split = f["recorders"][r["prefix"]]
        rows.append((f"risoux/{r['filename']}", f"risoux:{r['prefix']}", split, r["biophony"] == "1", r["prefix"]))
    m = pd.DataFrame(rows, columns=["local", "recordist", "split", "animal", "plot"])
    m = m[m["plot"].notna() & m.local.map(lambda p: (to / p).exists())].drop_duplicates("local")
    m["group"] = m.animal.map({True: ANIMAL, False: NOISE})
    m["id"] = "field:" + m.local
    m["species"] = None
    return m.sort_values("id").drop(columns=["animal", "plot"]).reset_index(drop=True)


def recordings(cfg: dict, root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / cfg["work"] / "field.parquet")
