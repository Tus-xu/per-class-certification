"""Engine protocol and a local vLLM implementation.

Importing vllm is deferred to construction time so CPU-only tests and the
statistics/data layers never load it.  One model is loaded at a time; the
orchestrator enforces the project GPU flock and serial model order.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol, Sequence


class EngineError(RuntimeError):
    """Infrastructure-level generation failure (retryable, bounded)."""


class Engine(Protocol):
    def generate(self, prompts: Sequence[str]) -> list[str]: ...


@dataclass(frozen=True)
class VLLMConfig:
    model_path: str
    model_id: str
    tensor_parallel_size: int = 2
    max_model_len: int = 4096
    max_new_tokens: int = 32
    gpu_memory_utilization: float = 0.85
    seed: int = 20261210
    generation_config: str = "auto"
    chat_template_kwargs: dict | None = None
    enforce_eager: bool = False
    dtype: str | None = None
    tokenizer_mode: str = "auto"
    config_format: str | None = None
    load_format: str | None = None
    limit_mm_per_prompt: dict | None = None
    max_num_seqs: int | None = None
    max_num_batched_tokens: int | None = None


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: tuple[int, ...]
    finish_reason: str | None
    prompt_token_ids_sha256: str


def _ids_of(value) -> list[int]:
    if isinstance(value, dict):
        value = value.get("input_ids", value)
    if hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list) and value and isinstance(value[0], list):
        value = value[0]
    return [int(x) for x in value]


class VLLMEngine:
    """Thin local vLLM wrapper using the official model chat template."""

    def __init__(self, cfg: VLLMConfig) -> None:
        self.cfg = cfg
        self._llm = None
        self._sampling = None

    def _load(self) -> None:
        if self._llm is not None:
            return
        try:
            from vllm import LLM, SamplingParams
        except Exception as exc:  # pragma: no cover - server-only path
            raise EngineError(f"vllm import failed: {exc}") from exc
        kwargs = dict(
            model=self.cfg.model_path,
            tensor_parallel_size=self.cfg.tensor_parallel_size,
            max_model_len=self.cfg.max_model_len,
            gpu_memory_utilization=self.cfg.gpu_memory_utilization,
            generation_config=self.cfg.generation_config,
            seed=self.cfg.seed,
            trust_remote_code=False,
            tokenizer_mode=self.cfg.tokenizer_mode,
        )
        if self.cfg.dtype:
            kwargs["dtype"] = self.cfg.dtype
        if self.cfg.enforce_eager:
            kwargs["enforce_eager"] = True
        if self.cfg.config_format:
            kwargs["config_format"] = self.cfg.config_format
        if self.cfg.load_format:
            kwargs["load_format"] = self.cfg.load_format
        if self.cfg.limit_mm_per_prompt:
            kwargs["limit_mm_per_prompt"] = dict(self.cfg.limit_mm_per_prompt)
        if self.cfg.max_num_seqs is not None:
            kwargs["max_num_seqs"] = self.cfg.max_num_seqs
        if self.cfg.max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = self.cfg.max_num_batched_tokens
        try:
            self._llm = LLM(**kwargs)
            self._sampling = SamplingParams(
                n=1,
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                seed=self.cfg.seed,
                max_tokens=self.cfg.max_new_tokens,
            )
        except Exception as exc:  # pragma: no cover - server-only path
            raise EngineError(f"vLLM load failed: {exc}") from exc

    def _render_ids(self, prompt: str) -> list[int]:
        tokenizer = self._llm.get_tokenizer()
        kwargs = {"add_generation_prompt": True, "tokenize": True}
        if self.cfg.chat_template_kwargs:
            kwargs.update(dict(self.cfg.chat_template_kwargs))
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], **kwargs
        )
        return _ids_of(rendered)

    def generate_with_metadata(self, prompts: Sequence[str]) -> list[Generation]:
        self._load()
        prompt_ids = [self._render_ids(p) for p in prompts]
        try:
            outputs = self._llm.generate(prompt_ids, sampling_params=self._sampling)
        except Exception as exc:  # pragma: no cover - server-only path
            raise EngineError(f"vLLM generation failed: {exc}") from exc
        if len(outputs) != len(prompts):
            raise EngineError(f"engine returned {len(outputs)} outputs for {len(prompts)} prompts")
        result = []
        for out, ids in zip(outputs, prompt_ids):
            try:
                choice = out.outputs[0]
                actual_prompt = list(getattr(out, "prompt_token_ids", ids))
                digest = sha256(json.dumps(actual_prompt, separators=(",", ":")).encode("utf-8")).hexdigest()
                result.append(Generation(
                    text=choice.text,
                    token_ids=tuple(int(x) for x in getattr(choice, "token_ids", ())),
                    finish_reason=getattr(choice, "finish_reason", None),
                    prompt_token_ids_sha256=digest,
                ))
            except Exception as exc:  # pragma: no cover
                raise EngineError(f"malformed engine output: {exc}") from exc
        return result

    def generate(self, prompts: Sequence[str]) -> list[str]:
        return [item.text for item in self.generate_with_metadata(prompts)]

    def close(self) -> None:
        self._llm = None
        try:
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
