"""Read a sealed aggregate release without opening inference or dataset files."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path, PurePosixPath

import yaml

from ..assets import DATASET_IDS, KNOWN_MODEL_IDS
from ..config import ProtocolConfig, load_protocol
from ..encoding import sha256_hex
from ..eval.analysis import SCHEMA_VERSION, AnalysisSettings
from ..locks import canonical_json

RELEASE_SCHEMA = "tacl4.paper-release.v1"
RELEASE_MANIFEST = "release_manifest.json"
SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Release:
    kind: str
    data_revision: str
    protocol: ProtocolConfig
    datasets: dict
    models: dict
    engine: dict
    cells: tuple[dict, ...]
    triage: dict | None
    source_hashes: dict[str, str]


def mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def array(value: object, name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def number(value: object, name: str) -> float | int:
    if (
        not isinstance(value, (float, int)) or isinstance(value, bool)
        or not isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    return value


def integer(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    return value


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _json(raw: bytes, name: str) -> dict:
    try:
        return mapping(json.loads(raw, object_pairs_hook=_unique_keys), name)
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc


def _read_reference(root: Path, entry: dict, source_hashes: dict[str, str]) -> dict:
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path or any(
        part in ("", ".", "..") for part in raw_path.split("/")
    ) or "\\" in raw_path or ":" in raw_path:
        raise ValueError(f"invalid release path {raw_path!r}")
    relative = PurePosixPath(raw_path)
    path = root.joinpath(*relative.parts)
    if (
        not path.resolve().is_relative_to(root)
        or any(root.joinpath(*relative.parts[:depth]).is_symlink()
               for depth in range(1, len(relative.parts) + 1))
    ):
        raise ValueError(f"invalid release path {raw_path!r}")
    if raw_path in source_hashes:
        raise ValueError(f"duplicate release path {raw_path!r}")
    expected = sha256(entry.get("sha256"), f"{raw_path} SHA-256")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"missing release artifact {raw_path!r}") from exc
    if sha256_hex(raw) != expected:
        raise ValueError(f"SHA-256 mismatch for {raw_path!r}")
    source_hashes[raw_path] = expected
    return _json(raw, "release artifact")


def load_release(
    release_path: str | Path,
    config_dir: str | Path,
    *,
    synthetic: bool,
) -> Release:
    manifest_path = Path(release_path)
    if manifest_path.is_dir():
        manifest_path /= RELEASE_MANIFEST
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"sealed paper release manifest required at {manifest_path}")
    raw_manifest = manifest_path.read_bytes()
    manifest = _json(raw_manifest, "paper release manifest")
    if manifest.get("schema") != RELEASE_SCHEMA:
        raise ValueError("unknown paper release schema")
    kind = manifest.get("kind")
    if kind not in ("formal", "synthetic"):
        raise ValueError("paper release kind must be formal or synthetic")
    if (kind == "synthetic") != synthetic:
        raise ValueError("synthetic mode requires a synthetic release and an explicit opt-in")
    data_revision = sha256(manifest.get("data_revision"), "data_revision")

    config_dir = Path(config_dir)
    protocol_path = config_dir / "protocol.yaml"
    if not protocol_path.is_file():
        protocol_path = config_dir / "protocol_tacl_r1_1.yaml"
    protocol = load_protocol(protocol_path)
    if manifest.get("protocol_version") != protocol.protocol_version:
        raise ValueError("release protocol does not match the frozen protocol")
    datasets_path = config_dir / "datasets.yaml"
    models_path = config_dir / "models.yaml"
    datasets = yaml.safe_load(datasets_path.read_bytes())["datasets"]
    model_config = yaml.safe_load(models_path.read_bytes())
    models = model_config["models"]
    if set(datasets) != set(DATASET_IDS) or not models or set(models) - set(KNOWN_MODEL_IDS):
        raise ValueError("configuration does not describe the frozen six-dataset model scope")
    declared_models = manifest.get("model_ids")
    if declared_models is None:
        declared_models = list(models)
    if not isinstance(declared_models, list) or set(declared_models) != set(models):
        raise ValueError("release model scope does not match the scoped configuration")
    source_hashes = {manifest_path.name: sha256_hex(raw_manifest)}
    for path in (protocol_path, datasets_path, models_path):
        source_hashes[f"config/{path.name}"] = sha256_hex(path.read_bytes())

    manifest_cells = {}
    for raw_entry in array(manifest.get("cells"), "release cells"):
        entry = mapping(raw_entry, "release cell entry")
        dataset, model = entry.get("dataset_id"), entry.get("model_id")
        if not isinstance(dataset, str) or dataset not in datasets:
            raise ValueError("unknown dataset in release matrix")
        if not isinstance(model, str) or model not in models:
            raise ValueError("unknown model in release matrix")
        if (dataset, model) in manifest_cells:
            raise ValueError(f"duplicate release matrix cell {dataset}/{model}")
        if entry.get("status") != "accepted":
            raise ValueError(f"release matrix cell {dataset}/{model} has not been accepted")
        manifest_cells[dataset, model] = entry
    full_matrix = {(dataset, model) for dataset in datasets for model in declared_models}
    if not manifest_cells or (kind == "formal" and set(manifest_cells) != full_matrix):
        missing = sorted(full_matrix - set(manifest_cells))
        raise ValueError(f"incomplete paper release matrix; missing {missing}")

    frozen_settings = asdict(AnalysisSettings.from_protocol(protocol_path))
    dataset_digests = {}
    cells = []
    root = manifest_path.parent.resolve()
    for dataset in DATASET_IDS:
        for model in declared_models:
            entry = manifest_cells.get((dataset, model))
            if entry is None:
                continue
            cell = _read_reference(root, entry, source_hashes)
            context = f"{dataset}/{model}"
            expected_fields = {
                "dataset_id": dataset, "model_id": model, "view": "within_source",
                "protocol_version": protocol.protocol_version, "status": "complete",
                "schema_version": SCHEMA_VERSION,
            }
            if kind == "formal":
                expected_fields.update(
                    data_revision=data_revision,
                    model_revision=models[model]["revision"],
                    settings=frozen_settings,
                    k_full=datasets[dataset]["k_full"],
                    k_eligible=datasets[dataset]["k_eligible"],
                )
            else:
                for key, value in (("data_revision", data_revision), ("model_revision", models[model]["revision"])):
                    if key in cell:
                        expected_fields[key] = value
            for key, expected in expected_fields.items():
                if cell.get(key) != expected:
                    raise ValueError(f"{context} cell {key} must equal {expected!r}")
            sha256(cell.get("commitment_sha256"), f"{context} commitment_sha256")
            if kind == "formal":
                digest = sha256(cell.get("dataset_lock_hash"), f"{context} dataset_lock_hash")
                if dataset_digests.setdefault(dataset, digest) != digest:
                    raise ValueError(f"{dataset} releases disagree on the dataset lock")
            k = integer(cell.get("k_full"), f"{context} K")
            k_e = integer(cell.get("k_eligible"), f"{context} K_e")
            if not 0 < k_e <= k:
                raise ValueError(f"{context} requires 0 < K_e <= K")
            for section in ("M01", "E01", "D01"):
                mapping(cell.get(section), f"{context} {section}")
            cells.append(cell)

    if kind == "formal" and sha256_hex(canonical_json(dataset_digests).encode("utf-8")) != data_revision:
        raise ValueError("release data revision does not bind its dataset locks")
    triage_ref = manifest.get("triage")
    triage = (
        None if triage_ref is None
        else _read_reference(root, mapping(triage_ref, "triage reference"), source_hashes)
    )
    return Release(
        kind, data_revision, protocol, datasets, models, model_config["engine"],
        tuple(cells), triage, source_hashes,
    )
