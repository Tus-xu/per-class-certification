"""Full tokenizer/chat-template preflight for the four locked models.

Run on the server with the project venv:
  venv/bin/python scripts/preflight_tokenizers.py

For each model it (a) builds the 82,707 content requests for that model lock,
(b) renders the official chat template with the mandatory Qwen thinking-off
switch, (c) tokenizes every prompt, and (d) checks that every legal label
response fits into max_new_tokens=32.  It writes per-model request files and
one aggregate report.  Any prompt > max_model_len or any label > 32 tokens is a
hard failure (exit 2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from per_class_cert.data.adapters import banking, clinc, maven, massive, medmentions, redocred  # noqa: E402
from per_class_cert.assets import load_data_locks  # noqa: E402
from per_class_cert.requests import build_request_set, write_request_set  # noqa: E402

DATA = ROOT / "artifacts"
RAW = DATA / "raw"
OUT = DATA / "preflight"
REQ_OUT = DATA / "requests"
MAX_MODEL_LEN = 4096
MAX_NEW_TOKENS = 32

MODULES = {
    "CLINC150": clinc,
    "BANKING77": banking,
    "MASSIVE_enUS": massive,
    "medmentions_full": medmentions,
    "redocred": redocred,
    "maven": maven,
}


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _ids_of(result) -> list[int]:
    if isinstance(result, dict):
        result = result.get("input_ids", result)
    if hasattr(result, "input_ids"):
        result = result.input_ids
    if hasattr(result, "tolist"):
        result = result.tolist()
    if isinstance(result, list) and result and isinstance(result[0], list):
        result = result[0]
    return [int(x) for x in result]


def _tokenizer_for(model_id: str, path: str):
    # torch must be imported before torchvision/transformers so the torchvision
    # C extension registers its kernels against the loaded torch.
    import torch  # noqa: F401

    if model_id == "Model04":
        # vLLM's mistral tokenizer mode is the deployment path for Ministral-3
        # (tokenizer_mode="mistral", Tekken tokenizer + Mistral chat format).
        from vllm.transformers_utils.tokenizer import get_tokenizer
        tok = get_tokenizer(path, tokenizer_mode="mistral", trust_remote_code=False)
        return tok, tok
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=False)
    return tok, tok


def _render_ids(chat_obj, prompt: str, model_id: str) -> list[int]:
    kwargs = {"add_generation_prompt": True, "tokenize": True}
    if model_id == "Model01":
        kwargs["enable_thinking"] = False
    return _ids_of(chat_obj.apply_chat_template([{"role": "user", "content": prompt}], **kwargs))


def _template_hash(chat_obj) -> str:
    tpl = getattr(chat_obj, "chat_template", None)
    if isinstance(tpl, dict):
        tpl = json.dumps(tpl, sort_keys=True, ensure_ascii=False)
    return _sha256_text(tpl or "")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs",
                        help="directory containing the scoped model_locks.json")
    parser.add_argument("--models", nargs="+", default=None,
                        help="only preflight these model IDs (default: all in the lock file)")
    args = parser.parse_args()
    locks = json.loads((args.config / "model_locks.json").read_text(encoding="utf-8"))
    selected = tuple(args.models or locks["models"])
    unknown = set(selected) - set(locks["models"])
    if unknown:
        raise SystemExit(f"models outside the scoped lock file: {sorted(unknown)}")
    if args.candidate_root:
        _, _, cap_method = load_data_locks(args.candidate_root / "locks")
        out = args.candidate_root / "preflight"
        request_out = args.candidate_root / "requests"
        if out.exists() or request_out.exists():
            raise SystemExit("candidate tokenizer preflight requires fresh output paths")
    else:
        cap_method = "legacy_sorted"
        out, request_out = OUT, REQ_OUT
    out.mkdir(parents=True, exist_ok=True)
    gen_hash = locks["generation_lock_hash"]
    bundles = {ds: mod.load(RAW / ds) for ds, mod in MODULES.items()}
    reports = {}
    hard_fail = False
    for model_id in selected:
        meta = locks["models"][model_id]
        path = meta["local_path"]
        report = {"model_id": model_id, "path": path, "max_model_len": MAX_MODEL_LEN,
                  "max_new_tokens": MAX_NEW_TOKENS}
        try:
            chat_obj, tok_obj = _tokenizer_for(model_id, path)
            report["processor_class"] = type(chat_obj).__name__
            report["tokenizer_class"] = type(tok_obj).__name__
            report["chat_template_sha256"] = _template_hash(chat_obj)
            eos = getattr(tok_obj, "eos_token_id", None)
            if eos is None:
                eos = []
            elif isinstance(eos, int):
                eos = [eos]
            report["eos_token_ids"] = [int(x) for x in list(eos)]
            try:
                def render_hash(prompt: str, _chat=chat_obj, _mid=model_id) -> str:
                    ids = _render_ids(_chat, prompt, _mid)
                    return hashlib.sha256(
                        json.dumps(ids, separators=(",", ":")).encode("utf-8")
                    ).hexdigest()

                rs = build_request_set(
                    bundles,
                    model_id=model_id,
                    model_lock_hash=meta["model_lock_hash"],
                    generation_lock_hash=gen_hash,
                    cap_method=cap_method,
                    render_fn=render_hash,
                )
                manifest = write_request_set(rs, request_out / model_id)
                report["request_manifest"] = manifest
                prompts = sorted(rs.requests.values(), key=lambda r: r.content_request_id)
                by_ds = {}
                max_len = 0
                longest_id = None
                over = []
                for r in prompts:
                    ids = _render_ids(chat_obj, r.prompt, model_id)
                    n = len(ids)
                    if n > max_len:
                        max_len, longest_id = n, r.content_request_id
                    by_ds.setdefault(r.dataset_id, [0, 0])
                    by_ds[r.dataset_id][0] += 1
                    by_ds[r.dataset_id][1] = max(by_ds[r.dataset_id][1], n)
                    if n + MAX_NEW_TOKENS > MAX_MODEL_LEN:
                        over.append((r.content_request_id, r.dataset_id, n))
                report["n_prompts"] = len(prompts)
                report["max_prompt_tokens"] = max_len
                report["longest_request_id"] = longest_id
                report["over_limit"] = len(over)
                report["over_limit_examples"] = over[:10]
                report["per_dataset"] = {
                    ds: {"n": v[0], "max_tokens": v[1]} for ds, v in sorted(by_ds.items())
                }
                # legal label outputs (candidate names differ across datasets)
                label_fail = []
                label_max = 0
                for ds, bundle in bundles.items():
                    for lab in bundle.labels:
                        if not lab.k_full_member:
                            continue
                        text = json.dumps(
                            {"label": lab.canonical_name},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        ids = _ids_of(tok_obj.encode(text, add_special_tokens=False))
                        tok_len = len(ids)
                        label_max = max(label_max, tok_len)
                        if tok_len > MAX_NEW_TOKENS:
                            label_fail.append((ds, lab.label_id, lab.canonical_name, tok_len))
                report["max_label_tokens"] = label_max
                report["label_too_long"] = label_fail[:20]
                report["n_label_too_long"] = len(label_fail)
                if over or label_fail:
                    hard_fail = True
            except Exception as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
                report["traceback"] = traceback.format_exc()
                hard_fail = True
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["traceback"] = traceback.format_exc()
            hard_fail = True
        reports[model_id] = report
        print(model_id, "max_prompt", report.get("max_prompt_tokens"),
              "over", report.get("over_limit"), "max_label", report.get("max_label_tokens"),
              "err", report.get("error"), flush=True)
    (out / "tokenizer_report.json").write_text(
        json.dumps(reports, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
        encoding="utf-8",
    )
    print("REPORT", out / "tokenizer_report.json", flush=True)
    sys.exit(2 if hard_fail else 0)


if __name__ == "__main__":
    main()
