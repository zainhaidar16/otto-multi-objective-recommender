"""Streaming IO: JSONL sessions -> flat memmap event arrays.

The raw train file is 10.5 GB / 216M events, so nothing here ever holds
the whole dataset in RAM.  Events are flattened once into typed binary
arrays (``aid`` int32, ``ts`` int64, ``typ`` int8) plus a session offset
table, then memory-mapped by every later stage.
"""
from __future__ import annotations

import gzip
import io
import json
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np

from .config import TYPE_TO_ID

try:  # orjson is ~4x faster on this file; stdlib fallback keeps it optional
    import orjson

    def _loads(line: bytes):
        return orjson.loads(line)
except ImportError:  # pragma: no cover
    def _loads(line: bytes):
        return json.loads(line)


def find_file(data_dir: str | Path, stem: str) -> Path:
    """Locate ``train``/``test`` as .jsonl, .jsonl.gz or a .zip holding one."""
    data_dir = Path(data_dir)
    for name in (f"{stem}.jsonl", f"{stem}.jsonl.gz", f"{stem}.zip",
                 f"otto-recsys-{stem}.jsonl"):
        p = data_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"No {stem}.jsonl[.gz|.zip] in {data_dir}")


def iter_sessions(path: str | Path) -> Iterator[dict]:
    """Yield ``{"session": int, "events": [...]}`` dicts from any container."""
    path = Path(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            inner = [n for n in zf.namelist() if n.endswith(".jsonl")]
            if not inner:
                raise ValueError(f"No .jsonl inside {path}: {zf.namelist()}")
            with zf.open(inner[0]) as fh:
                for line in io.BufferedReader(fh, buffer_size=1 << 20):
                    if line.strip():
                        yield _loads(line)
    elif path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            for line in fh:
                if line.strip():
                    yield _loads(line)
    else:
        with open(path, "rb", buffering=1 << 20) as fh:
            for line in fh:
                if line.strip():
                    yield _loads(line)


class EventStore:
    """Memory-mapped flat event arrays for one split (train/test)."""

    def __init__(self, directory: str | Path):
        d = Path(directory)
        self.dir = d
        self.session_ids = np.load(d / "session_ids.npy", mmap_mode="r")
        self.offsets = np.load(d / "offsets.npy", mmap_mode="r")  # len = n+1
        self.aid = np.memmap(d / "aid.bin", dtype=np.int32, mode="r")
        self.ts = np.memmap(d / "ts.bin", dtype=np.int64, mode="r")
        self.typ = np.memmap(d / "typ.bin", dtype=np.int8, mode="r")

    @property
    def n_sessions(self) -> int:
        return len(self.session_ids)

    @property
    def n_events(self) -> int:
        return len(self.aid)

    def session_events(self, i: int):
        """(aid, ts, typ) numpy views for session row ``i``."""
        s, e = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.aid[s:e], self.ts[s:e], self.typ[s:e]

    def stats(self) -> dict:
        counts = np.zeros(3, dtype=np.int64)
        seen = np.zeros(int(self.aid.max()) + 1 if self.n_events else 1,
                        dtype=bool)
        for s in range(0, self.n_events, 20_000_000):
            e = min(s + 20_000_000, self.n_events)
            counts += np.bincount(np.asarray(self.typ[s:e]), minlength=3)
            seen[np.asarray(self.aid[s:e])] = True
        return {
            "sessions": int(self.n_sessions),
            "events": int(self.n_events),
            "clicks": int(counts[0]),
            "carts": int(counts[1]),
            "orders": int(counts[2]),
            "unique_aids": int(seen.sum()),
            "ts_min": int(self.ts.min()) if self.n_events else None,
            "ts_max": int(self.ts.max()) if self.n_events else None,
        }


def _flatten_polars(path: Path, out: Path,
                    max_sessions: int | None) -> EventStore | None:
    """Fast path: Polars' Rust NDJSON parser, exploded in session chunks.

    A pure-Python loop over 216M events takes ~30+ minutes; this takes
    a few minutes.  Returns None if Polars is unavailable.
    """
    try:
        import polars as pl
    except ImportError:
        return None
    schema = {"session": pl.Int64,
              "events": pl.List(pl.Struct({"aid": pl.Int64,
                                           "ts": pl.Int64,
                                           "type": pl.Utf8}))}
    lf = pl.scan_ndjson(path, schema=schema)
    if max_sessions:
        lf = lf.head(max_sessions)
    meta = lf.select("session",
                     pl.col("events").list.len().alias("n")).collect()
    session_ids = meta["session"].to_numpy()
    offsets = np.zeros(len(session_ids) + 1, dtype=np.int64)
    np.cumsum(meta["n"].to_numpy(), out=offsets[1:])
    type_map = {"clicks": 0, "carts": 1, "orders": 2}
    with open(out / "aid.bin", "wb") as fa, open(out / "ts.bin", "wb") as ft, \
            open(out / "typ.bin", "wb") as fy:
        done = 0
        events_lf = lf.select("events").explode("events").unnest("events")
        for chunk in events_lf.collect_batches(chunk_size=5_000_000):
            chunk["aid"].to_numpy().astype(np.int32).tofile(fa)
            chunk["ts"].to_numpy().astype(np.int64).tofile(ft)
            chunk["type"].replace_strict(type_map, return_dtype=pl.Int8) \
                .to_numpy().astype(np.int8).tofile(fy)
            done += chunk.height
            print(f"  flattened {done:,}/{offsets[-1]:,} events",
                  flush=True)
    np.save(out / "session_ids.npy", session_ids.astype(np.int64))
    np.save(out / "offsets.npy", offsets)
    return EventStore(out)


def flatten(path: str | Path, out_dir: str | Path,
            max_sessions: int | None = None) -> EventStore:
    """Stream a JSONL file into an :class:`EventStore` on disk."""
    path = Path(path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        store = _flatten_polars(path, out, max_sessions)
        if store is not None:
            return store
    session_ids: list[int] = []
    offsets: list[int] = [0]
    total = 0
    with open(out / "aid.bin", "wb") as fa, open(out / "ts.bin", "wb") as ft, \
            open(out / "typ.bin", "wb") as fy:
        aids: list[int] = []
        tss: list[int] = []
        typs: list[int] = []

        def flush():
            if aids:
                np.asarray(aids, dtype=np.int32).tofile(fa)
                np.asarray(tss, dtype=np.int64).tofile(ft)
                np.asarray(typs, dtype=np.int8).tofile(fy)
                aids.clear(); tss.clear(); typs.clear()

        for row in iter_sessions(path):
            events = row["events"]
            session_ids.append(int(row["session"]))
            for ev in events:
                aids.append(int(ev["aid"]))
                tss.append(int(ev["ts"]))
                typs.append(TYPE_TO_ID[ev["type"]])
            total += len(events)
            offsets.append(total)
            if len(aids) >= 2_000_000:
                flush()
            if max_sessions and len(session_ids) >= max_sessions:
                break
        flush()
    np.save(out / "session_ids.npy", np.asarray(session_ids, dtype=np.int64))
    np.save(out / "offsets.npy", np.asarray(offsets, dtype=np.int64))
    return EventStore(out)


def item_popularity(store: EventStore, max_aid: int,
                    ts_from: int | None = None,
                    ts_to: int | None = None) -> np.ndarray:
    """(max_aid+1, 3) int32 event counts per aid and type, chunked."""
    pop = np.zeros((max_aid + 1, 3), dtype=np.int64)
    chunk = 20_000_000
    for s in range(0, store.n_events, chunk):
        e = min(s + chunk, store.n_events)
        aid = np.asarray(store.aid[s:e])
        typ = np.asarray(store.typ[s:e])
        if ts_from is not None or ts_to is not None:
            ts = np.asarray(store.ts[s:e])
            keep = np.ones(len(aid), dtype=bool)
            if ts_from is not None:
                keep &= ts >= ts_from
            if ts_to is not None:
                keep &= ts < ts_to
            aid, typ = aid[keep], typ[keep]
        for t in range(3):
            pop[:, t] += np.bincount(aid[typ == t], minlength=max_aid + 1)
    return pop.astype(np.int32)
