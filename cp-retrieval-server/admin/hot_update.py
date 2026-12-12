from __future__ import annotations

from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import uuid

from admin.local_admin import private_directory
from retrieval.retrieval_state import ReadWriteLock, load_bundle, validate_stable_prefix


def _format_eta(seconds: float | None) -> str | None:
    if seconds is None or seconds < 0:
        return None
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(0.0, float(raw))
    except ValueError:
        return default


class HotUpdateController:
    def __init__(self, data, encoder, activate, model_fingerprint: str, update_root: str | Path,
                 state_path: str | Path, query_tokens: int, embedding_tokens: int = 2048) -> None:
        self.lock = ReadWriteLock()
        self._update_lock = threading.Lock()
        self._data = data
        self._encoder = encoder
        self._activate = activate
        self._fingerprint = model_fingerprint
        self._root = Path(update_root).resolve()
        private_directory(self._root)
        self._state_path = Path(state_path)
        private_directory(self._state_path.parent)
        self._length = query_tokens
        self._embedding_length = embedding_tokens
        self._bundle = None
        self._previous = None
        self._generation = 0
        self._job_lock = threading.Lock()
        self._job = None
        self._cancel_job = threading.Event()
        raw_status = os.getenv("BUILD_STATUS_FILE", "").strip()
        self._status_file = Path(raw_status) if raw_status else (self._state_path.parent / "build_status.json")

    def _write_status_file(self, snapshot: dict) -> None:
        try:
            self._status_file.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".build_status.", dir=self._status_file.parent, text=True)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(snapshot, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
                    stream.flush()
                os.replace(tmp, self._status_file)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        except OSError:
            pass

    def _bundle_path(self, value) -> Path:
        if not isinstance(value, str):
            raise ValueError("Bundle must be a local directory path")
        path = Path(value).resolve(strict=True)
        if not path.is_relative_to(self._root) or path == self._root:
            raise ValueError("Bundle must be inside DATA_UPDATE_ROOT")
        return path

    def _validate_length(self, value) -> int:
        if type(value) is not int or value not in (2048, 8192) or value > self._encoder.capacity:
            raise ValueError("Length must be 2048 or 8192 and fit the running engine capacity")
        return value

    def _persist(self, bundle, length: int) -> None:
        payload = {"schema_version": 1, "model_fingerprint": self._fingerprint,
                   "bundle": str(bundle) if bundle else None, "query_tokens": length,
                   "previous": {"bundle": str(self._bundle) if self._bundle else None,
                                "query_tokens": self._length}}
        descriptor, temporary = tempfile.mkstemp(dir=self._state_path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._state_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def restore(self) -> None:
        if not self._state_path.exists():
            return
        if self._state_path.is_symlink():
            raise ValueError("Active state cannot be a symlink")
        payload = json.loads(self._state_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1 or payload.get("model_fingerprint") != self._fingerprint:
            raise ValueError("Persisted update state belongs to a different model")
        length = self._validate_length(payload.get("query_tokens"))
        bundle = self._bundle_path(payload["bundle"]) if payload.get("bundle") else None
        data = load_bundle(bundle, self._fingerprint, self._data.embeddings.shape[1]) if bundle else self._data
        if bundle:
            validate_stable_prefix(self._data.probs, data.probs)
        previous = None
        pointer = payload.get("previous")
        if isinstance(pointer, dict):
            previous_length = self._validate_length(pointer.get("query_tokens"))
            previous_bundle = self._bundle_path(pointer["bundle"]) if pointer.get("bundle") else None
            previous_data = load_bundle(previous_bundle, self._fingerprint, self._data.embeddings.shape[1]) if previous_bundle else self._data
            previous = (previous_data, previous_length, previous_bundle,
                        previous_data.manifest["max_seq_length"] if previous_data.manifest else 2048)
        self._commit(data, length, bundle, persist=False)
        self._previous = previous

    def _commit(self, data, length: int, bundle, persist: bool = True) -> None:
        with self.lock.write():
            old = (self._data, self._length, self._bundle, self._embedding_length)
            try:
                self._encoder.set_max_seq_length(length)
                self._activate(data, length)
                if persist:
                    self._persist(bundle, length)
            except BaseException:
                self._encoder.set_max_seq_length(old[1])
                self._activate(old[0], old[1])
                raise
            self._previous = old
            self._data = data
            self._length = length
            self._bundle = bundle
            self._embedding_length = data.manifest["max_seq_length"] if data.manifest else 2048
            self._generation += 1

    def _start_build(self, message: dict) -> dict:
        input_path = self._bundle_path(message.get("input"))
        if not input_path.is_file():
            raise ValueError("Build input must be a JSONL file inside DATA_UPDATE_ROOT")
        name = message.get("version")
        if not isinstance(name, str) or not name or name in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in name):
            raise ValueError("Version must be a simple local directory name")
        output = self._root / name
        length = self._validate_length(message.get("tokens", 8192))
        if output.exists():
            raise ValueError("Version directory already exists")
        raw_export = message.get("export_embs")
        export_embs: Path | None = None
        if raw_export is not None:
            if not isinstance(raw_export, str) or not raw_export.strip() or not raw_export.endswith(".npy"):
                raise ValueError("export_embs must be a .npy file path")
            export_embs = Path(raw_export).expanduser()
            if export_embs.is_symlink():
                raise ValueError("export_embs cannot be a symlink")
            if not export_embs.parent.is_dir():
                raise ValueError("export_embs parent directory does not exist")
        auto_reload = bool(message.get("auto_reload", False))
        is_async = getattr(self._encoder, "_vllm_mode", "sync") == "async"
        idle_wait = _env_float("BUILD_IDLE_WAIT", 0.0 if is_async else 15.0)
        item_gap = _env_float("BUILD_ITEM_GAP", 0.05 if is_async else 1.0)
        if "idle_wait" in message and message["idle_wait"] is not None:
            idle_wait = max(0.0, float(message["idle_wait"]))
        if "item_gap" in message and message["item_gap"] is not None:
            item_gap = max(0.0, float(message["item_gap"]))
        with self._job_lock:
            if self._job and self._job["state"] in ("running", "reloading"):
                raise ValueError("A build is already running")
            with self.lock.read():
                base = self._data
            self._cancel_job = threading.Event()
            now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
            self._job = {
                "id": uuid.uuid4().hex[:12],
                "state": "running",
                "version": name,
                "bundle": str(output),
                "tokens": length,
                "auto_reload": auto_reload,
                "export_embs": str(export_embs) if export_embs else None,
                "status_file": str(self._status_file),
                "idle_wait": idle_wait,
                "item_gap": item_gap,
                "started_at": now_iso,
                "updated_at": now_iso,
                "elapsed_seconds": 0.0,
                "done": 0,
                "total": 0,
                "computed_unique": 0,
                "compute_total": 0,
                "compute_percent": 0.0,
                "eta_seconds": None,
                "eta_human": None,
            }
            snapshot = dict(self._job)
            self._write_status_file(snapshot)
            thread = threading.Thread(
                target=self._build,
                args=(input_path, output, base, length, export_embs, auto_reload, idle_wait, item_gap),
                daemon=True,
                name="incremental-problem-build",
            )
            thread.start()
            return snapshot

    def _build(
        self,
        input_path,
        output,
        base,
        length,
        export_embs: Path | None = None,
        auto_reload: bool = False,
        idle_wait: float = 0.0,
        item_gap: float = 0.05,
    ) -> None:
        from admin.prepare_update import prepare_bundle
        from encoder.async_pooler import EncoderBusyError, EncoderTimeoutError

        started_mono = time.monotonic()
        compute_started_mono: float | None = None
        supports_bg = "background" in inspect.signature(self._encoder.encode_at_length).parameters

        def progress(values):
            nonlocal compute_started_mono
            now_mono = time.monotonic()
            computed = int(values.get("computed_unique", 0))
            compute_total = int(values.get("compute_total", 0))
            if computed > 0 and compute_started_mono is None:
                compute_started_mono = now_mono
            avg_sec = None
            eta_sec = None
            if compute_total > 0:
                pct = round(100.0 * computed / compute_total, 2)
                if computed >= 2 and compute_started_mono is not None:
                    # Estimate from observed encoding cadence starting after the first item
                    rate_elapsed = max(now_mono - compute_started_mono, 1e-3)
                    avg_sec = round(rate_elapsed / (computed - 1), 2)
                    eta_sec = round(avg_sec * max(compute_total - computed, 0), 1)
                elif computed == 1:
                    elapsed_so_far = max(now_mono - started_mono, 1e-3)
                    avg_sec = round(elapsed_so_far, 2)
                    eta_sec = round(avg_sec * max(compute_total - computed, 0), 1)
            else:
                pct = 100.0 if values.get("done", 0) >= values.get("total", 0) and values.get("total", 0) > 0 else 0.0
            with self._job_lock:
                self._job.update(values)
                self._job.update(
                    updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    elapsed_seconds=round(now_mono - started_mono, 1),
                    compute_percent=pct,
                    avg_seconds_per_compute=avg_sec,
                    eta_seconds=eta_sec,
                    eta_human=_format_eta(eta_sec),
                )
                snapshot = dict(self._job)
            self._write_status_file(snapshot)

        def encode(text, limit):
            timeouts = 0
            while not self._cancel_job.is_set():
                try:
                    if supports_bg:
                        result = self._encoder.encode_at_length(
                            text,
                            limit,
                            background=True,
                            idle_wait=idle_wait,
                            cancelled=self._cancel_job,
                        )
                    else:
                        result = self._encoder.encode_at_length(text, limit)
                    if item_gap > 0:
                        self._cancel_job.wait(item_gap)
                    return result
                except EncoderBusyError:
                    self._cancel_job.wait(0.1)
                except EncoderTimeoutError:
                    timeouts += 1
                    if timeouts >= 3:
                        raise
                    self._cancel_job.wait(1)
            raise RuntimeError("Bundle build cancelled")

        try:
            checkpoint_dir = self._root / f".partial-{output.name}"
            manifest = prepare_bundle(
                input_path,
                output,
                base,
                self._fingerprint,
                length,
                self._encoder.full_token_count,
                encode,
                progress=progress,
                cancelled=self._cancel_job,
                export_input_embs=export_embs,
                checkpoint_dir=checkpoint_dir,
            )
            if auto_reload:
                with self._job_lock:
                    self._job.update(
                        state="reloading",
                        stats=manifest["stats"],
                        updated_at=datetime.now().astimezone().isoformat(timespec="seconds"),
                        elapsed_seconds=round(time.monotonic() - started_mono, 1),
                    )
                    snapshot = dict(self._job)
                self._write_status_file(snapshot)
                with self._update_lock:
                    data = load_bundle(output, self._fingerprint, self._data.embeddings.shape[1])
                    validate_stable_prefix(self._data.probs, data.probs)
                    self._commit(data, length, output)
                with self._job_lock:
                    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
                    self._job.update(
                        state="reloaded",
                        active=True,
                        stats=manifest["stats"],
                        compute_percent=100.0,
                        eta_seconds=0.0,
                        eta_human="0s",
                        updated_at=now_iso,
                        finished_at=now_iso,
                        elapsed_seconds=round(time.monotonic() - started_mono, 1),
                    )
                    snapshot = dict(self._job)
                self._write_status_file(snapshot)
                print(f"[hot-update] auto-reloaded bundle {output} ({len(data.probs)} problems)", flush=True)
                if export_embs is not None:
                    print(f"[hot-update] exported aligned embeddings to {export_embs}", flush=True)
            else:
                with self._job_lock:
                    now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
                    self._job.update(
                        state="ready",
                        stats=manifest["stats"],
                        compute_percent=100.0,
                        eta_seconds=0.0,
                        eta_human="0s",
                        updated_at=now_iso,
                        finished_at=now_iso,
                        elapsed_seconds=round(time.monotonic() - started_mono, 1),
                    )
                    snapshot = dict(self._job)
                self._write_status_file(snapshot)
        except Exception as error:
            with self._job_lock:
                now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
                self._job.update(
                    state="failed",
                    error=str(error),
                    updated_at=now_iso,
                    finished_at=now_iso,
                    elapsed_seconds=round(time.monotonic() - started_mono, 1),
                )
                snapshot = dict(self._job)
            self._write_status_file(snapshot)

    def status(self) -> dict:
        with self.lock.read():
            result = {"generation": self._generation, "problems": len(self._data.probs),
                      "query_tokens": self._length, "embedding_tokens": self._embedding_length,
                      "engine_capacity": self._encoder.capacity,
                      "bundle": str(self._bundle) if self._bundle else None,
                      "rollback_available": self._previous is not None}
        with self._job_lock:
            result["build"] = dict(self._job) if self._job else None
        if hasattr(self._encoder, "status"):
            result["encoder"] = self._encoder.status()
        return result

    def handle(self, message: dict) -> dict:
        command = message.get("command")
        if command == "status":
            return self.status()
        if command == "build":
            return self._start_build(message)
        if command == "cancel-build":
            self._cancel_job.set()
            return self.status()
        if command not in ("set-query-length", "reload", "rollback"):
            raise ValueError("Unsupported local command")
        with self._update_lock:
            if command == "set-query-length":
                length = self._validate_length(message.get("tokens"))
                self._commit(self._data, length, self._bundle)
            elif command == "reload":
                bundle = self._bundle_path(message.get("bundle"))
                data = load_bundle(bundle, self._fingerprint, self._data.embeddings.shape[1])
                validate_stable_prefix(self._data.probs, data.probs)
                length = self._validate_length(message.get("tokens", self._length))
                self._commit(data, length, bundle)
            else:
                if self._previous is None:
                    raise ValueError("No previous snapshot to roll back to")
                data, length, bundle, _ = self._previous
                self._commit(data, length, bundle)
        return self.status()
