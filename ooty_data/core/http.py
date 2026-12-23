"""Polite, resumable HTTP client with per-host rate limits and backoff."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from ooty_data.core.config import sanitize_ntfs_component
from ooty_data.core.log import JsonlLogger
from ooty_data.core.verify import sha256_file

DEFAULT_HOST_LIMITS: dict[str, tuple[int, float]] = {
    # host_substring: (max_concurrent, min_interval_seconds)
    "storage.googleapis.com": (16, 0.0),
    "static.inaturalist.org": (4, 0.05),
    "inaturalist-open-data.s3.amazonaws.com": (4, 0.05),
    "api.inaturalist.org": (2, 1.0),
    "api.gbif.org": (3, 0.34),
    "api.open-meteo.com": (1, 1.05),
    "huggingface.co": (4, 0.0),
    "raw.githubusercontent.com": (4, 0.0),
    "github.com": (2, 0.2),
    "codeload.github.com": (2, 0.2),
    "lila.science": (2, 0.2),
}

RETRY_STATUS = {429, 500, 502, 503, 504}
BACKOFF_SECONDS = (1.0, 2.0, 4.0, 8.0, 16.0)


@dataclass
class DownloadResult:
    ok: bool
    path: Path
    bytes_written: int = 0
    sha256: str = ""
    status_code: int = 0
    content_type: str = ""
    skipped: bool = False
    error: str = ""


class _HostGate:
    def __init__(self, max_concurrent: int, min_interval: float) -> None:
        self.sem = threading.Semaphore(max(1, max_concurrent))
        self.min_interval = max(0.0, min_interval)
        self._rate_lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        self.sem.acquire()
        if self.min_interval > 0:
            sleep_for = 0.0
            with self._rate_lock:
                now = time.monotonic()
                if now < self._next_allowed:
                    sleep_for = self._next_allowed - now
                    self._next_allowed += self.min_interval
                else:
                    self._next_allowed = now + self.min_interval
            if sleep_for > 0:
                time.sleep(sleep_for)

    def release(self) -> None:
        self.sem.release()


class PoliteClient:
    """Thread-safe requests wrapper with per-host semaphores, rate limits, and .part resume."""

    def __init__(
        self,
        user_agent: str = "ooty-hacks-research/0.1",
        *,
        host_limits: dict[str, tuple[int, float]] | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        logger: JsonlLogger | None = None,
        backoff_schedule: tuple[float, ...] = BACKOFF_SECONDS,
        auth_headers: dict[str, dict[str, str]] | None = None,
    ) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_retries = max_retries
        self.logger = logger
        self.backoff_schedule = backoff_schedule
        self._host_limits = dict(DEFAULT_HOST_LIMITS)
        if host_limits:
            self._host_limits.update(host_limits)
        self._auth_headers = auth_headers or {}
        self._gates: dict[str, _HostGate] = {}
        self._gates_lock = threading.Lock()
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update({"User-Agent": self.user_agent})
            self._local.session = sess
        return sess

    def _gate_for(self, url: str) -> _HostGate:
        host = (urlparse(url).hostname or "default").lower()
        with self._gates_lock:
            gate = self._gates.get(host)
            if gate is None:
                limit = (4, 0.05)
                for pat, cfg in self._host_limits.items():
                    if pat in host:
                        limit = cfg
                        break
                gate = _HostGate(*limit)
                self._gates[host] = gate
            return gate

    def _extra_headers(self, url: str) -> dict[str, str]:
        host = (urlparse(url).hostname or "").lower()
        out: dict[str, str] = {}
        for pat, hdrs in self._auth_headers.items():
            if pat in host:
                out.update(hdrs)
        return out

    def _parse_retry_after(self, resp: requests.Response, fallback: float) -> float:
        raw = resp.headers.get("Retry-After")
        if raw:
            try:
                val = float(raw.strip())
                return max(0.0, min(val, 60.0))
            except ValueError:
                pass
        return fallback

    def request(
        self,
        method: str,
        url: str,
        *,
        step: str = "http",
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_body: Any = None,
        auth: tuple[str, str] | None = None,
        stream: bool = False,
        timeout: float | None = None,
    ) -> requests.Response:
        gate = self._gate_for(url)
        merged_headers = self._extra_headers(url)
        if headers:
            merged_headers.update(headers)
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            gate.acquire()
            try:
                resp = self._session().request(
                    method,
                    url,
                    headers=merged_headers,
                    params=params,
                    json=json_body,
                    auth=auth,
                    stream=stream,
                    timeout=timeout or self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError, requests.RequestException) as e:
                last_err = e
                gate.release()
                if attempt + 1 < self.max_retries:
                    delay = self.backoff_schedule[min(attempt, len(self.backoff_schedule) - 1)]
                    if self.logger:
                        self.logger.warn(step, "http_retry", url=url, attempt=attempt + 1, error=str(e), sleep_s=delay)
                    time.sleep(delay)
                    continue
                raise
            else:
                gate.release()
                if resp.status_code in RETRY_STATUS and attempt + 1 < self.max_retries:
                    fallback = self.backoff_schedule[min(attempt, len(self.backoff_schedule) - 1)]
                    delay = self._parse_retry_after(resp, fallback)
                    resp.close()
                    if self.logger:
                        self.logger.warn(
                            step,
                            "http_retry_status",
                            url=url,
                            status=resp.status_code,
                            attempt=attempt + 1,
                            sleep_s=delay,
                        )
                    time.sleep(delay)
                    continue
                return resp
        if last_err is not None:
            raise last_err
        raise RuntimeError(f"Exhausted retries for {url}")

    def get_json(
        self,
        url: str,
        *,
        step: str = "http",
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        auth: tuple[str, str] | None = None,
        timeout: float | None = None,
    ) -> tuple[int, Any]:
        resp = self.request("GET", url, step=step, params=params, headers=headers, auth=auth, timeout=timeout)
        try:
            code = resp.status_code
            if code in (204, 404):
                return code, None
            resp.raise_for_status()
            if not resp.text.strip():
                return code, None
            return code, resp.json()
        finally:
            resp.close()

    def download_file(
        self,
        url: str,
        dest: Path,
        *,
        state_dir: Path | None = None,
        step: str = "download",
        expected_size: int | None = None,
        expected_sha256: str | None = None,
        force: bool = False,
        headers: dict[str, str] | None = None,
        max_bytes: int | None = None,
        timeout: float | None = None,
    ) -> DownloadResult:
        """Download url to dest via .part file with HTTP Range resume and atomic rename."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not force and dest.exists() and dest.stat().st_size > 0:
            sz = dest.stat().st_size
            size_ok = expected_size is None or sz == expected_size
            if size_ok:
                digest = sha256_file(dest)
                if expected_sha256 is None or digest == expected_sha256:
                    return DownloadResult(
                        ok=True,
                        path=dest,
                        bytes_written=sz,
                        sha256=digest,
                        skipped=True,
                    )

        part_name = sanitize_ntfs_component(f"{dest.name}.part")
        if state_dir is not None:
            parts_dir = state_dir / "parts"
            parts_dir.mkdir(parents=True, exist_ok=True)
            # Hash dest string briefly to avoid collisions across subdirs
            import hashlib

            tag = hashlib.sha1(str(dest).encode("utf-8")).hexdigest()[:12]
            part_path = parts_dir / f"{tag}_{part_name}"
        else:
            part_path = dest.with_name(part_name)

        if force and part_path.exists():
            part_path.unlink()

        t0 = time.monotonic()
        existing = part_path.stat().st_size if part_path.exists() else 0
        req_headers = dict(headers or {})
        if existing > 0:
            req_headers["Range"] = f"bytes={existing}-"

        try:
            resp = self.request("GET", url, step=step, headers=req_headers, stream=True, timeout=timeout)
        except Exception as e:
            return DownloadResult(ok=False, path=dest, error=f"{type(e).__name__}: {e}")

        try:
            code = resp.status_code
            if code == 416 and existing > 0:
                # Part file already complete
                digest = sha256_file(part_path)
                part_path.replace(dest)
                return DownloadResult(
                    ok=True,
                    path=dest,
                    bytes_written=dest.stat().st_size,
                    sha256=digest,
                    status_code=code,
                )
            if code not in (200, 206):
                return DownloadResult(ok=False, path=dest, status_code=code, error=f"HTTP {code}")

            mode = "ab" if (code == 206 and existing > 0) else "wb"
            if mode == "wb":
                existing = 0

            written = existing
            with part_path.open(mode) as f:
                for chunk in resp.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    f.write(chunk)
                    written += len(chunk)
                    if max_bytes is not None and written > max_bytes:
                        return DownloadResult(ok=False, path=dest, status_code=code, error=f"exceeded max_bytes={max_bytes}")

            content_type = resp.headers.get("Content-Type", "").split(";", 1)[0].strip()
        except Exception as e:
            return DownloadResult(ok=False, path=dest, error=f"{type(e).__name__}: {e}")
        finally:
            resp.close()

        if expected_size is not None and written != expected_size:
            return DownloadResult(
                ok=False,
                path=dest,
                bytes_written=written,
                status_code=code,
                error=f"size mismatch: got {written}, expected {expected_size}",
            )
        digest = sha256_file(part_path)
        if expected_sha256 is not None and digest != expected_sha256:
            part_path.unlink(missing_ok=True)
            return DownloadResult(
                ok=False,
                path=dest,
                bytes_written=written,
                status_code=code,
                error=f"sha256 mismatch: got {digest[:12]}, expected {expected_sha256[:12]}",
            )

        part_path.replace(dest)
        ms = int((time.monotonic() - t0) * 1000)
        if self.logger:
            self.logger.info(step, "download_ok", url=url, path=str(dest), bytes=written, ms=ms, status=code)
        return DownloadResult(
            ok=True,
            path=dest,
            bytes_written=written,
            sha256=digest,
            status_code=code,
            content_type=content_type,
        )
