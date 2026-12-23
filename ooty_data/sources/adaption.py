"""D8 — Adaption sponsor track stub (never spends credits without explicit approval)."""

from __future__ import annotations

from ooty_data.core.config import Config
from ooty_data.sources.base import RunOptions, RunResult


def run_stage(cfg: Config, stage: str, opts: RunOptions) -> RunResult:
    res = RunResult()
    if not cfg.has_env("ADAPTION_API_KEY"):
        raise RuntimeError("ADAPTION_API_KEY not set in .env")
    if stage == "estimate":
        print("[adaption] estimate only — no credits spent. Requires explicit user approval before running invent/adaptive/translate.")
        return res
    raise RuntimeError(f"Stop point: Adaption stage '{stage}' would spend credits. Ask the user for explicit approval first.")
