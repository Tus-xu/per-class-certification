# Per-Class Certification and Annotation Budget Planning

Code, split indices, prompt templates, and verification tables for **Per-Class Certification and Annotation Budget Planning with Limited Gold-Standard Data**.

The repository implements the three-stage framework from the paper:

1. **Per-class recall certification**: exact one-sided binomial test cutoffs $c^*(m; \tau, \alpha)$ with family-wise error control and zero-hit upper bounds $u(m; \alpha_0)$.
2. **Cross-size coverage forecasting**: three-tier predictors (mean recall, variance-corrected Beta fit, and per-class plug-in or Jeffreys-smoothed counts).
3. **Gain-guided budget allocation**: exact dynamic programming over non-monotone integer cutoff curves, together with class-state diagnostics.

## Installation

Python 3.10 or newer is required.

```bash
git clone https://github.com/Tus-xu/per-class-certification.git
cd per-class-certification
pip install -e .
```

Optional dependency groups:

```bash
pip install -e ".[dev]"        # pytest test suite
pip install -e ".[report]"     # matplotlib figure rendering
pip install -e ".[triage]"     # scikit-learn diagnostic tree baseline
pip install -e ".[inference]"  # vLLM 0.20.1, transformers, huggingface-hub (GPU)
```

## Quick Start: Offline Verification (CPU Only)

All main tables (Tables 1--4), worked examples (Figures 1--2), Section 6 analyses, and supplementary tables (Appendix Tables B1--B9) can be verified offline in under two seconds using only the Python standard library and the released summary CSVs under `data/results/`:

```bash
python scripts/verify_paper_tables.py
```

To verify the normative numerical vectors (hashing, PCG64 seed derivation, exact binomial cutoffs, power values, and DP solver):

```bash
python -m per_class_cert selftest
```

To regenerate the controlled simulation tables (Appendix Table B5 distributional sensitivity and Table B7 document-cluster null simulation) from scratch on CPU:

```bash
python scripts/run_appendix_numeric.py --output outputs/appendix_numeric
```

## Python API

The statistical core in `per_class_cert.stats` can be used directly on per-class hit counts $(c_j, m_j)$ from any multiclass evaluation:

```python
import numpy as np
from per_class_cert.stats.binomial import certify, k_star, power, tau
from per_class_cert.stats.decision import dp_solve

K = 150
ref_tau = tau(alpha0=0.05, n=24)       # 1 - 0.05^(1/24) ~= 0.1173
alpha = 0.025 / K                      # Bonferroni per-class level

# Stage 1: Certify classes from m=12 pilot examples
pilot_hits = [10, 6, 4, 0]
m_pilot = 12
cut_12 = k_star(m_pilot, ref_tau, alpha)
certified = [certify(c, m_pilot, ref_tau, alpha) for c in pilot_hits]

# Stage 3: Exact DP budget allocation on a fresh confirmation set (m_base=12, cap=12)
m_base, cap, budget = 12, 12, 24
utility = np.array([
    [power(m_base + b, c / m_pilot, k_star(m_base + b, ref_tau, alpha)) for b in range(cap + 1)]
    for c in pilot_hits
])
plan = dp_solve(utility, budget=budget, cap=cap)
print(plan.b, plan.value)
```

## Repository Structure

```text
configs/                  Frozen dataset, model, decoding, and protocol configurations
data/
├── splits/               Frozen PCG64 split locks (instance ID hashes and counts; no raw text)
├── registries/           Canonical label registries for MedMentions, Re-DocRED, and MAVEN
└── results/              Aggregate summary CSVs and reanalysis outputs for table verification
scripts/
├── verify_paper_tables.py    Stdlib verifier for all paper and appendix tables
├── run_appendix_numeric.py   Controlled simulations (Appendix Tables B5 and B7)
├── build_intent_registry.py  Cross-dataset near-duplicate registry for intent benchmarks
├── build_data_locks.py       Deterministic dataset lock builder from raw corpora
├── download_models.py        Pinned Hugging Face checkpoint downloader with LFS verification
├── build_model_locks.py      Local model SHA-256 lock builder
├── preflight_tokenizers.py   Full chat-template and token-length preflight (4,096 / 32)
├── preflight_gpu.py          Single-GPU vLLM technical preflight
├── strict_json_m01.py        Offline strict plain-JSON re-scoring (Appendix Table B1)
├── run_pipeline.sh           End-to-end 4-model inference, analysis, and report script
└── reanalysis/               CPU reanalysis suite for tau=11.73%, tau=30%, and diagnostics
src/per_class_cert/       Core Python package (stats, data adapters, prompts, parsing, vLLM, eval, report)
tests/                    Unit and verification test suite
```

## Full Reproduction Pipeline

We do not redistribute third-party corpora or model weights. Exact upstream commits, download URIs, SHA-256 checksums, and licenses for all six datasets (CLINC150, BANKING77, MASSIVE en-US, MedMentions, Re-DocRED, MAVEN) are pinned in `configs/datasets.yaml`. Exact Hugging Face repository IDs, revision hashes, and decoding parameters for the four 8B--9B models (`Qwen/Qwen3-8B`, `ibm-granite/granite-4.1-8b`, `zai-org/glm-4-9b-chat-hf`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`) are pinned in `configs/models.yaml` and `configs/model_locks.json`.

1. **Prepare datasets and split locks**: place the six official raw datasets under `artifacts/raw/<dataset_id>/` matching `configs/datasets.yaml`, build the cross-dataset intent deduplication registry, and rebuild the split locks:
   ```bash
   python scripts/build_intent_registry.py
   python scripts/build_data_locks.py --raw-dir artifacts/raw --out-dir artifacts/locks
   ```
   The resulting hashes match the released split indices in `data/splits/` (`data_revision = d1334e8e401455beb4205d54c851979e5d915bff1a1afe4fdfdf7b82335171eb`).

2. **Download models and run preflight** (requires a 24 GB CUDA GPU for BF16 vLLM inference):
   ```bash
   python scripts/download_models.py --config configs/models.yaml --models-dir models
   python scripts/preflight_tokenizers.py --config configs --candidate-root artifacts
   python scripts/preflight_gpu.py --model Model01 --config configs --artifacts artifacts \
     --output artifacts/preflight/Model01.tp1.json --chunk-size 64
   ```

3. **Run inference, evaluation, and reporting**:
   ```bash
   bash scripts/run_pipeline.sh
   ```
   Prompt rendering (Appendix A.2) is implemented in `src/per_class_cert/prompts.py`, and main/strict parsers are implemented in `src/per_class_cert/parse.py`.

## Tests

```bash
pytest -q
```

Adapter tests that read raw third-party corpora are automatically skipped unless the raw datasets are placed in `artifacts/raw/`.

## Citation

```bibtex
@article{per-class-certification-2026,
  title   = {Per-Class Certification and Annotation Budget Planning with Limited Gold-Standard Data},
  author  = {Anonymous Authors},
  journal = {Transactions of the Association for Computational Linguistics},
  year    = {2026}
}
```

## License

Code and summary tables in this repository are released under the [MIT License](LICENSE). The six underlying benchmark datasets and four open-source language models remain subject to their respective upstream licenses listed in `configs/datasets.yaml` and `src/per_class_cert/report/tables.py`.
