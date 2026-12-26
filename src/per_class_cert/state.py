"""SQLite run-state leases and atomic shard commits (08 run state section).

Guarantees:

* ``(run_id, stage, shard)`` is claimed with ``BEGIN IMMEDIATE``; an active
  lease with a unique ``owner_token`` and heartbeat TTL blocks all other
  owners.  An expired lease may only be re-claimed (by CAS) after the recorded
  owner process is confirmed dead.
* Commits validate the temp shard's row count and SHA-256, fsync the file, then
  publish with no-overwrite semantics (hard link + temp unlink; an O_EXCL
  placeholder + atomic replace fallback), fsync the directory, and only then
  record the commit row.  Duplicate commits are rejected.
* ``append_manifest`` writes canonical JSONL (sorted keys, compact separators,
  no NaN) and fsyncs each line.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

TEMP_SUFFIX = ".tmp"
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class StateError(RuntimeError):
    """Run-state protocol violation."""


class ShardValidationError(StateError):
    """Temp shard failed checksum or row-count validation."""


def temp_path_for(artifact_path: str | os.PathLike[str]) -> Path:
    """Temp path convention: the final artifact path plus ``.tmp``."""
    return Path(str(artifact_path) + TEMP_SUFFIX)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count_rows(path: Path) -> int:
    count = 0
    with open(path, "rb") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _fsync_file(path: Path) -> None:
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """Best-effort directory fsync (unsupported on Windows)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _process_alive(pid: int) -> bool:
    """Best-effort liveness check for the recorded lease owner process."""
    if pid is None or int(pid) <= 0:
        return False
    pid = int(pid)
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _validate_token(token: Any) -> str:
    if not isinstance(token, str) or not token:
        raise ValueError(f"owner_token must be a non-empty string, got {token!r}")
    return token


def _validate_ttl(ttl_s: Any) -> float:
    if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)):
        raise ValueError(f"ttl_s must be a number, got {ttl_s!r}")
    ttl = float(ttl_s)
    if not math.isfinite(ttl) or ttl <= 0.0:
        raise ValueError(f"ttl_s must be a finite positive number, got {ttl_s!r}")
    return ttl


def _validate_pid(pid: Any) -> int:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise ValueError(f"owner_pid must be a positive int, got {pid!r}")
    return pid


def _validate_sha(sha256: Any) -> str:
    if not isinstance(sha256, str) or not _SHA256_RE.match(sha256):
        raise ValueError(f"sha256 must be a 64-digit hex string, got {sha256!r}")
    return sha256.lower()


def _validate_rows(n_rows: Any) -> int:
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 0:
        raise ValueError(f"n_rows must be a non-negative int, got {n_rows!r}")
    return n_rows


def _key(run_id: Any, stage: Any, shard: Any) -> tuple[str, str, str]:
    return str(run_id), str(stage), str(shard)


class StateStore:
    """Lease and commit state for one experiment state database."""

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        clock=None,
        artifact_root: str | os.PathLike[str] | None = None,
        busy_timeout_s: float = 30.0,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock if clock is not None else time.time
        self._artifact_root = Path(artifact_root) if artifact_root is not None else None
        self._busy_timeout_s = float(busy_timeout_s)
        self._lock = threading.RLock()
        self._init_schema()

    # -- infrastructure -------------------------------------------------
    def _now(self) -> float:
        return float(self._clock())

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.path),
            timeout=self._busy_timeout_s,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.execute(f"PRAGMA busy_timeout={int(self._busy_timeout_s * 1000)}")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                try:
                    conn.execute("PRAGMA journal_mode=WAL")
                except sqlite3.DatabaseError:
                    pass
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS leases (
                        run_id TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        shard TEXT NOT NULL,
                        owner_token TEXT NOT NULL,
                        owner_pid INTEGER NOT NULL,
                        heartbeat_utc REAL NOT NULL,
                        ttl_s REAL NOT NULL,
                        state TEXT NOT NULL,
                        PRIMARY KEY (run_id, stage, shard)
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS commits (
                        run_id TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        shard TEXT NOT NULL,
                        artifact_path TEXT NOT NULL,
                        sha256 TEXT NOT NULL,
                        n_rows INTEGER NOT NULL,
                        committed_utc REAL NOT NULL,
                        PRIMARY KEY (run_id, stage, shard)
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_commits_run ON commits(run_id)"
                )
            finally:
                conn.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")
        finally:
            conn.close()

    @staticmethod
    def _is_committed(conn: sqlite3.Connection, run: str, stage: str, shard: str) -> bool:
        row = conn.execute(
            "SELECT 1 FROM commits WHERE run_id=? AND stage=? AND shard=?",
            (run, stage, shard),
        ).fetchone()
        return row is not None

    def is_committed(self, run_id: Any, stage: Any, shard: Any) -> bool:
        run, stage, shard = _key(run_id, stage, shard)
        conn = self._connect()
        try:
            return self._is_committed(conn, run, stage, shard)
        finally:
            conn.close()

    def verify_commit(self, run_id: str, stage: str, shard: str, path: Path) -> bool:
        key = _key(run_id, stage, shard)
        conn = self._connect()
        try:
            record = conn.execute(
                "SELECT artifact_path, sha256, n_rows FROM commits "
                "WHERE run_id=? AND stage=? AND shard=?", key
            ).fetchone()
        finally:
            conn.close()
        if record is None:
            return False
        recorded_path, digest, rows = record
        if (path.resolve() != Path(recorded_path).resolve() or not path.is_file()
                or _sha256_file(path) != digest or _count_rows(path) != rows):
            raise ShardValidationError(f"committed shard failed hash/row verification: {path}")
        return True

    # -- leases ---------------------------------------------------------
    def claim(
        self,
        run_id: Any,
        stage: Any,
        shard: Any,
        owner_token: str,
        ttl_s: float,
        owner_pid: int | None = None,
    ) -> bool:
        """Atomically claim ``(run_id, stage, shard)`` under a heartbeat TTL."""
        run, stage, shard = _key(run_id, stage, shard)
        token = _validate_token(owner_token)
        ttl = _validate_ttl(ttl_s)
        pid = os.getpid() if owner_pid is None else _validate_pid(owner_pid)
        now = self._now()
        with self._transaction() as conn:
            if self._is_committed(conn, run, stage, shard):
                return False
            row = conn.execute(
                "SELECT owner_token, owner_pid, heartbeat_utc, ttl_s, state "
                "FROM leases WHERE run_id=? AND stage=? AND shard=?",
                (run, stage, shard),
            ).fetchone()
            if row is not None:
                old_token, old_pid, heartbeat, old_ttl, state = row
                if state == "active":
                    if old_token == token:
                        conn.execute(
                            "UPDATE leases SET owner_pid=?, heartbeat_utc=?, ttl_s=?, state='active' "
                            "WHERE run_id=? AND stage=? AND shard=?",
                            (pid, now, ttl, run, stage, shard),
                        )
                        return True
                    if now <= float(heartbeat) + float(old_ttl):
                        return False
                    if _process_alive(int(old_pid)):
                        return False
                elif state == "expired":
                    if _process_alive(int(old_pid)):
                        return False
                elif state == "committed":
                    return False
                cursor = conn.execute(
                    "UPDATE leases SET owner_token=?, owner_pid=?, heartbeat_utc=?, ttl_s=?, "
                    "state='active' WHERE run_id=? AND stage=? AND shard=? "
                    "AND owner_token=? AND state=?",
                    (token, pid, now, ttl, run, stage, shard, old_token, state),
                )
                if cursor.rowcount != 1:
                    return False
            else:
                conn.execute(
                    "INSERT INTO leases(run_id, stage, shard, owner_token, owner_pid, "
                    "heartbeat_utc, ttl_s, state) VALUES (?, ?, ?, ?, ?, ?, ?, 'active')",
                    (run, stage, shard, token, pid, now, ttl),
                )
            return True

    def heartbeat(
        self,
        run_id: Any,
        stage: Any,
        shard: Any,
        owner_token: str,
        ttl_s: float | None = None,
    ) -> bool:
        """Refresh the heartbeat (and optionally the TTL) of an owned lease."""
        run, stage, shard = _key(run_id, stage, shard)
        token = _validate_token(owner_token)
        ttl = None if ttl_s is None else _validate_ttl(ttl_s)
        now = self._now()
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT owner_token, state FROM leases WHERE run_id=? AND stage=? AND shard=?",
                (run, stage, shard),
            ).fetchone()
            if row is None or row[0] != token or row[1] != "active":
                return False
            if ttl is None:
                conn.execute(
                    "UPDATE leases SET heartbeat_utc=? WHERE run_id=? AND stage=? AND shard=?",
                    (now, run, stage, shard),
                )
            else:
                conn.execute(
                    "UPDATE leases SET heartbeat_utc=?, ttl_s=? WHERE run_id=? AND stage=? AND shard=?",
                    (now, ttl, run, stage, shard),
                )
            return True

    def release(self, run_id: Any, stage: Any, shard: Any, owner_token: str) -> bool:
        """Release an owned lease (works even if its TTL has expired)."""
        run, stage, shard = _key(run_id, stage, shard)
        token = _validate_token(owner_token)
        with self._transaction() as conn:
            cursor = conn.execute(
                "DELETE FROM leases WHERE run_id=? AND stage=? AND shard=? AND owner_token=?",
                (run, stage, shard, token),
            )
            return cursor.rowcount > 0

    def expire(
        self,
        run_id: Any,
        stage: Any | None = None,
        shard: Any | None = None,
    ) -> list[tuple[str, str]]:
        """Mark dead, expired active leases as ``expired``; return their keys."""
        run = str(run_id)
        now = self._now()
        query = "SELECT stage, shard, owner_pid, heartbeat_utc, ttl_s FROM leases WHERE run_id=? AND state='active'"
        params: list[Any] = [run]
        if stage is not None:
            query += " AND stage=?"
            params.append(str(stage))
        if shard is not None:
            query += " AND shard=?"
            params.append(str(shard))
        expired: list[tuple[str, str]] = []
        with self._transaction() as conn:
            rows = conn.execute(query, params).fetchall()
            for stage_value, shard_value, pid, heartbeat, ttl in rows:
                if now <= float(heartbeat) + float(ttl):
                    continue
                if _process_alive(int(pid)):
                    continue
                conn.execute(
                    "UPDATE leases SET state='expired' WHERE run_id=? AND stage=? AND shard=?",
                    (run, stage_value, shard_value),
                )
                expired.append((str(stage_value), str(shard_value)))
        return expired

    def _lease_state(self, run: str, stage: str, shard: str) -> str | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT state FROM leases WHERE run_id=? AND stage=? AND shard=?",
                (run, stage, shard),
            ).fetchone()
            return None if row is None else str(row[0])
        finally:
            conn.close()

    def recover_orphans(self, run_id: Any) -> list[str]:
        """Expire dead leases and delete stale temp shards when provably safe."""
        run = str(run_id)
        actions: list[str] = []
        for stage, shard in self.expire(run):
            actions.append(f"lease:{stage}:{shard}")
        if self._artifact_root is None:
            return actions
        root = self._artifact_root / run
        if not root.exists():
            return actions

        conn = self._connect()
        try:
            committed = {
                Path(str(row[0])).resolve()
                for row in conn.execute(
                    "SELECT artifact_path FROM commits WHERE run_id=?", (run,)
                ).fetchall()
            }
        finally:
            conn.close()

        for temp in sorted(root.rglob("*" + TEMP_SUFFIX)):
            final = Path(str(temp)[: -len(TEMP_SUFFIX)])
            try:
                relative = final.relative_to(root)
            except ValueError:
                continue
            parts = relative.parts
            if len(parts) < 2:
                continue
            stage, shard = parts[0], "/".join(parts[1:])
            state = self._lease_state(run, stage, shard)
            safe = (
                final.resolve() in committed
                or state in (None, "expired", "committed")
            )
            if not safe:
                continue
            try:
                temp.unlink()
            except OSError:
                continue
            actions.append(f"temp:{temp}")
        return actions

    # -- commits --------------------------------------------------------
    def commit(
        self,
        run_id: Any,
        stage: Any,
        shard: Any,
        artifact_path: str | os.PathLike[str],
        sha256: str,
        n_rows: int,
        *,
        owner_token: str | None = None,
        already_published: bool = False,
    ) -> bool:
        """Validate a temp shard and publish it with no-overwrite semantics."""
        run, stage, shard = _key(run_id, stage, shard)
        expected_sha = _validate_sha(sha256)
        expected_rows = _validate_rows(n_rows)
        if owner_token is not None:
            _validate_token(owner_token)
        artifact = Path(artifact_path)
        temp = artifact if already_published else temp_path_for(artifact)
        if already_published and owner_token is None:
            raise StateError("adopting a published shard requires its lease")
        now = self._now()
        with self._transaction() as conn:
            if self._is_committed(conn, run, stage, shard):
                return False
            if owner_token is not None:
                row = conn.execute(
                    "SELECT owner_token, state FROM leases "
                    "WHERE run_id=? AND stage=? AND shard=?",
                    (run, stage, shard),
                ).fetchone()
                if row is None or row[0] != owner_token or row[1] != "active":
                    raise StateError("lease is not held by the supplied owner_token")
            if not temp.exists():
                raise ShardValidationError(f"temp shard is missing: {temp}")
            actual_sha = _sha256_file(temp)
            if actual_sha.lower() != expected_sha:
                raise ShardValidationError(
                    f"temp shard sha256 mismatch: expected {expected_sha}, got {actual_sha}"
                )
            actual_rows = _count_rows(temp)
            if actual_rows != expected_rows:
                raise ShardValidationError(
                    f"temp shard row count mismatch: expected {expected_rows}, got {actual_rows}"
                )
            _fsync_file(temp)
            artifact.parent.mkdir(parents=True, exist_ok=True)
            if not already_published:
                if artifact.exists():
                    raise StateError(f"destination already exists: {artifact}")
                self._publish_no_overwrite(temp, artifact)
            _fsync_dir(artifact.parent)
            conn.execute(
                "INSERT INTO commits(run_id, stage, shard, artifact_path, sha256, "
                "n_rows, committed_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run, stage, shard, str(artifact), expected_sha, expected_rows, now),
            )
            conn.execute(
                "UPDATE leases SET state='committed' "
                "WHERE run_id=? AND stage=? AND shard=?",
                (run, stage, shard),
            )
            return True

    @staticmethod
    def _publish_no_overwrite(temp: Path, destination: Path) -> None:
        try:
            os.link(str(temp), str(destination))
        except FileExistsError:
            raise StateError(f"destination already exists: {destination}") from None
        except OSError:
            # Filesystem without hard links: an O_EXCL placeholder reserves the
            # name with no-overwrite semantics, then atomically replaces it.
            try:
                fd = os.open(str(destination), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            except FileExistsError:
                raise StateError(f"destination already exists: {destination}") from None
            os.close(fd)
            try:
                os.replace(str(temp), str(destination))
            except BaseException:
                try:
                    os.unlink(str(destination))
                except OSError:
                    pass
                raise
        else:
            try:
                os.unlink(str(temp))
            except OSError:
                pass

    # -- manifest -------------------------------------------------------
    def append_manifest(
        self, row: Mapping[str, Any], path: str | os.PathLike[str] | None = None
    ) -> str:
        """Append one canonical JSON line to the manifest JSONL and fsync it."""
        if not isinstance(row, Mapping):
            raise ValueError("manifest row must be a mapping")
        try:
            line = json.dumps(
                dict(row),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"manifest row is not canonical-JSON serializable: {exc}")
        target = Path(path) if path is not None else self.path.parent / "manifest.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with open(target, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        return line
