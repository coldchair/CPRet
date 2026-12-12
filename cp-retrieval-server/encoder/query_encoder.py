from __future__ import annotations

from contextlib import contextmanager
import os
import threading
import time
from typing import Sequence

import numpy as np


class QueryEncoder:
    """Query-only adapter with matching tokenization and float32 outputs."""

    def __init__(
        self,
        model_path: str,
        backend: str,
        max_seq_length: int = 2048,
        use_bf16: bool = True,
        engine_max_seq_length: int | None = None,
    ) -> None:
        self.capacity = engine_max_seq_length or max_seq_length
        if not 1 <= max_seq_length <= self.capacity:
            raise ValueError("Query length must fit within encoder capacity")
        if backend not in {"sentence_transformers", "vllm"}:
            raise ValueError(f"Unknown ENCODER_BACKEND: {backend!r}")
        self.backend = backend
        self.max_seq_length = max_seq_length
        self._lock = threading.RLock()
        self._prio_cond = threading.Condition()
        self._active_users = 0
        self._bg_running = False
        self._last_user_end = 0.0

        if backend == "sentence_transformers":
            import torch
            from sentence_transformers import SentenceTransformer

            kwargs = {"torch_dtype": torch.bfloat16} if use_bf16 else {}
            cpu_lookup = os.getenv("ST_CPU_LOOKUP") == "1"
            if os.getenv("ST_FLASH_ATTN") == "1":
                kwargs["attn_implementation"] = "flash_attention_2"
            self._model = SentenceTransformer(
                device="cpu" if cpu_lookup else None,
                model_name_or_path=model_path,
                trust_remote_code=True,
                model_kwargs=kwargs,
            )
            if cpu_lookup or kwargs.get("attn_implementation"):
                backbone = self._model[0].auto_model
                backbone.config.use_cache = False
            if cpu_lookup:
                # encode() calls .to(device) every time. Keep the frozen lookup
                # tensor outside parameters/buffers so only selected rows move.
                class CPUEmbedding(torch.nn.Module):
                    def __init__(self, table):
                        super().__init__()
                        self.weight = table.weight.detach().cpu()

                    def forward(self, ids):
                        rows = torch.nn.functional.embedding(ids.cpu(), self.weight)
                        return rows.to(ids.device)

                backbone.set_input_embeddings(CPUEmbedding(backbone.get_input_embeddings()))
                if self.capacity > 2048 and backbone.config.model_type == "qwen3":
                    # Only the token-wise MLP is split. Attention still sees the full query.
                    class ChunkedMLP(torch.nn.Module):
                        def __init__(self, mlp):
                            super().__init__()
                            self.mlp = mlp

                        def forward(self, x):
                            if x.size(1) <= 2048:
                                return self.mlp(x)
                            return torch.cat([self.mlp(part) for part in x.split(2048, dim=1)], dim=1)

                    for layer in backbone.layers:
                        layer.mlp = ChunkedMLP(layer.mlp)
                    self._low_vram_long_context = True
                self._model.to("cuda")
            self._model.max_seq_length = max_seq_length
            self.tokenizer = self._model.tokenizer
            if kwargs.get("attn_implementation") == "flash_attention_2":
                self.tokenizer.padding_side = "left"
        else:
            from transformers import AutoConfig, AutoTokenizer
            from vllm.config import PoolerConfig

            self._vllm_mode = os.getenv("VLLM_MODE", "async").strip().lower()
            if self._vllm_mode not in {"async", "sync"}:
                raise ValueError("VLLM_MODE must be async or sync")

            config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            native_capacity = getattr(config, "max_position_embeddings", 0)
            if self.capacity > native_capacity:
                raise ValueError(f"Encoder capacity exceeds native model limit {native_capacity}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_path, trust_remote_code=True
            )
            self._engine_options = dict(
                model=model_path,
                runner="pooling",
                convert="embed",
                trust_remote_code=True,
                dtype="bfloat16" if use_bf16 else "float32",
                max_model_len=self.capacity,
                hf_overrides={"model_max_length": native_capacity},
                max_num_seqs=int(os.getenv("VLLM_MAX_NUM_SEQS", "2")),
                max_num_batched_tokens=int(os.getenv("VLLM_MAX_NUM_BATCHED_TOKENS", "2048")),
                gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.8")),
                enforce_eager=os.getenv("VLLM_ENFORCE_EAGER", "false").lower()
                in {"1", "true", "yes", "on"},
                enable_chunked_prefill=True,
                enable_prefix_caching=False,
                async_scheduling=False,
                pooler_config=PoolerConfig(pooling_type="LAST", use_activation=True),
            )
            if self._vllm_mode == "sync":
                from vllm import LLM

                self._model = LLM(**self._engine_options)
            else:
                from vllm import AsyncEngineArgs, AsyncLLMEngine, PoolingParams
                from encoder.async_pooler import AsyncPooler

                self._engine_options.update(
                    scheduling_policy="priority",
                    long_prefill_token_threshold=int(os.getenv("VLLM_LONG_PREFILL_THRESHOLD", "512")),
                    long_prefill_token_threshold_adaptive=False,
                )
                engine_args = AsyncEngineArgs(**self._engine_options, enable_log_requests=False)
                self._async_pooler = AsyncPooler(
                    lambda: AsyncLLMEngine.from_engine_args(engine_args),
                    lambda: PoolingParams(task="embed", use_activation=True),
                    max_pending=int(os.getenv("ENCODER_MAX_PENDING", "32")),
                    timeout=float(os.getenv("ENCODER_TIMEOUT_SECONDS", "120")),
                )
        self.tokenizer.model_max_length = max_seq_length

    def set_max_seq_length(self, length: int) -> None:
        if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= self.capacity:
            raise ValueError(f"Query length must be between 1 and {self.capacity}")
        with self._lock:
            self.max_seq_length = length
            self.tokenizer.model_max_length = length
            if self.backend == "sentence_transformers":
                self._model.max_seq_length = length

    def token_ids(self, text: str) -> list[int]:
        with self._lock:
            return self.tokenizer(
                text.strip(),
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_seq_length,
            )["input_ids"]

    def count_tokens(self, text: str) -> int:
        with self._lock:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_seq_length,
            )
            return len(encoded["input_ids"])

    def full_token_count(self, text: str) -> int:
        with self._lock:
            return len(self.tokenizer(text.strip(), add_special_tokens=True,
                                      truncation=False)["input_ids"])

    @contextmanager
    def _user_slot(self):
        with self._prio_cond:
            self._active_users += 1
            try:
                self._prio_cond.wait_for(lambda: not self._bg_running)
            except BaseException:
                self._active_users -= 1
                self._prio_cond.notify_all()
                raise
        try:
            yield
        finally:
            with self._prio_cond:
                self._active_users -= 1
                self._last_user_end = time.monotonic()
                self._prio_cond.notify_all()

    @contextmanager
    def _background_slot(self, idle_wait: float = 0.0, cancelled=None):
        wait_s = max(0.0, float(idle_wait))
        with self._prio_cond:
            while True:
                if cancelled is not None and cancelled.is_set():
                    raise RuntimeError("Bundle build cancelled")
                if self._active_users > 0 or self._bg_running:
                    self._prio_cond.wait(timeout=0.25)
                    continue
                if wait_s > 0.0 and self._last_user_end > 0.0:
                    remaining = wait_s - (time.monotonic() - self._last_user_end)
                    if remaining > 0.0:
                        self._prio_cond.wait(timeout=min(remaining, 0.25))
                        continue
                self._bg_running = True
                break
        try:
            yield
        finally:
            with self._prio_cond:
                self._bg_running = False
                self._prio_cond.notify_all()

    def encode_at_length(
        self,
        text: str,
        length: int,
        *,
        background: bool = False,
        idle_wait: float = 0.0,
        cancelled=None,
    ) -> np.ndarray:
        if type(length) is not int or not 1 <= length <= self.capacity:
            raise ValueError(f"Query length must be between 1 and {self.capacity}")
        if getattr(self, "_vllm_mode", "sync") == "async":
            return self._encode_async([text], length, priority=10)[0]
        slot = (
            self._background_slot(idle_wait=idle_wait, cancelled=cancelled)
            if background
            else self._user_slot()
        )
        with slot, self._lock:
            previous = self.max_seq_length
            self.set_max_seq_length(length)
            try:
                return self._encode_batch_locked([text])[0]
            finally:
                self.set_max_seq_length(previous)

    def _encode_async(self, texts: Sequence[str], length: int | None = None,
                      priority: int = 0) -> np.ndarray:
        with self._lock:
            limit = self.max_seq_length if length is None else length
            prompts = [self.tokenizer(text.strip(), add_special_tokens=True,
                                      truncation=True, max_length=limit)["input_ids"] for text in texts]
        return self._normalise(self._async_pooler.encode_batch(prompts, priority=priority))

    def _encode_batch_locked(self, texts: Sequence[str]) -> np.ndarray:
        texts = [text.strip() for text in texts]
        if self.backend == "sentence_transformers":
            import torch

            low_vram = getattr(self, "_low_vram_long_context", False)
            try:
                embeddings = self._model.encode(
                    texts,
                    batch_size=1 if low_vram else 4,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                ).to(torch.float32).cpu().numpy()
            finally:
                # Release large temporary blocks after long queries on 8 GB GPUs.
                if low_vram and torch.cuda.memory_reserved() > 7500 * 1024**2:
                    torch.cuda.empty_cache()
        else:
            prompts = [{"prompt_token_ids": self.token_ids(text)} for text in texts]
            outputs = self._model.embed(prompts, use_tqdm=False)
            embeddings = np.asarray(
                [output.outputs.embedding for output in outputs], dtype=np.float32
            )
        return self._normalise(embeddings)

    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            raise ValueError("At least one query is required")
        if getattr(self, "_vllm_mode", "sync") == "async":
            return self._encode_async(texts)
        with self._user_slot(), self._lock:
            return self._encode_batch_locked(texts)

    @staticmethod
    def _normalise(embeddings: np.ndarray) -> np.ndarray:
        embeddings = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if not np.all(np.isfinite(embeddings)) or np.any(norms <= 0):
            raise ValueError("Encoder returned invalid query embeddings")
        return embeddings / norms

    def encode(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]

    def status(self) -> dict:
        result = {
            "backend": self.backend,
            "mode": getattr(self, "_vllm_mode", "sync"),
            "active_users": self._active_users,
            "background_running": self._bg_running,
        }
        if hasattr(self, "_engine_options"):
            result.update({key: self._engine_options[key] for key in
                           ("max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill")})
        if hasattr(self, "_async_pooler"):
            result.update(self._async_pooler.status())
        return result

    def close(self) -> None:
        if hasattr(self, "_async_pooler"):
            self._async_pooler.close()


def create_encoder(
    model_path: str,
    backend: str = "sentence_transformers",
    max_seq_length: int = 2048,
    use_bf16: bool = True,
    engine_max_seq_length: int | None = None,
) -> QueryEncoder:
    return QueryEncoder(model_path, backend, max_seq_length, use_bf16, engine_max_seq_length)
