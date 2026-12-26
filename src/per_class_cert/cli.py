"""``python -m per_class_cert selftest``: print and assert all normative vectors."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .encoding import length_prefix, sha256_hex
from .rand import derive_seed_u64
from .roles import role_from_hash_int
from .stats.binomial import k_star, power, tau
from .stats.decision import dp_solve

SEED_VECTOR = (
    20261210,
    "primary",
    "CLINC150",
    "pilot",
    "alarm",
    0,
)
SEED_EXPECTED = 70650058966060074622941885862371873046
K_TABLE = [
    (150, 6, 5),
    (150, 12, 7),
    (150, 24, 11),
    (77, 24, 10),
    (60, 24, 10),
    (127, 24, 11),
    (96, 24, 10),
    (168, 24, 11),
]


def _selftest() -> int:
    lines: list[str] = ["[per_class_cert selftest] protocol tacl-r1.1 normative vectors"]

    encoded = length_prefix(["a", "bc"])
    assert encoded.hex() == "0000000161000000026263", encoded.hex()
    lines.append(f"length_prefix(['a','bc']) hex = {encoded.hex()}")

    digest = sha256_hex(encoded)
    expected_digest = (
        "b534ce16ac9c8b36823f39a395ce8e0e3c7ad9605b82b5444f18cadacd217a5d"
    )
    assert digest == expected_digest, digest
    lines.append(f"length_prefix sha256 = {digest}")

    seed = derive_seed_u64(*SEED_VECTOR)
    assert seed == SEED_EXPECTED, seed
    lines.append(
        "derived_seed(root=20261210, phase=primary, dataset=CLINC150, "
        f"role=pilot, label=alarm, replicate=0) = {seed}"
    )

    frozen_tau = tau(0.05, 24)
    assert abs(frozen_tau - 0.1173461562) < 1e-9, frozen_tau
    lines.append(f"tau(0.05, 24) = {frozen_tau}")

    for K, n, want in K_TABLE:
        got = k_star(n, frozen_tau, 0.025 / K)
        assert got == want, (K, n, want, got)
        lines.append(f"K={K} alpha={0.025 / K!r} n={n} -> {got}")

    p1 = power(24, 0.20, k_star(24, frozen_tau, 0.05))
    assert abs(p1 - 0.188929) < 1e-5, p1
    lines.append(f"power(24, 0.20, k*=7) = {p1}")

    p2 = power(24, 0.25, 7)
    assert abs(p2 - 0.392588) < 1e-5, p2
    lines.append(f"power(24, 0.25, 7) = {p2}")

    p3 = power(6, 0.8, 5)
    assert abs(p3 - 0.65536) < 1e-9, p3
    lines.append(f"power(6, 0.8, 5) = {p3}")

    assert role_from_hash_int(2**62 - 1) == "pilot"
    assert role_from_hash_int(2**62) == "target"
    lines.append("role boundary: 2^62-1 -> pilot, 2^62 -> target")

    utility = np.array([[0.0, 0.2, 0.9]] * 3, dtype=float)
    allocation = dp_solve(utility, budget=2, cap=2)
    assert allocation.b == (0, 0, 2), allocation.b
    assert abs(allocation.value - 0.9) < 1e-12, allocation.value
    assert allocation.cost == 2
    lines.append(
        f"dp_solve(U(3x3), 2, 2) -> b={allocation.b} value={allocation.value} cost={allocation.cost}"
    )

    lines.append("selftest OK")
    print("\n".join(lines))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m per_class_cert",
        description="Per-class certification and budget planning CLI",
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("selftest", help="assert normative vectors and exit 0")
    audit = subparsers.add_parser("audit", help="verify locks and optionally rebuild the inventory read-only")
    audit.add_argument("--raw-audit", action="store_true", help="rebuild and compare the protocol cap")
    audit.add_argument("--candidate-out", type=Path, help="write the rebuilt PCG64 assets to a new staging directory")
    audit.add_argument("--book", type=Path, default=Path(".."))
    audit.add_argument("--probe", type=Path, nargs="+", help="test that the Linux strategy worker cannot read these canaries")
    audit.add_argument("--model", choices=("Model01", "Model02", "Model03", "Model04"))

    freeze = subparsers.add_parser("freeze", help="bind approved scope and actual TP=2 evidence")
    freeze.add_argument("--evidence", type=Path, required=True)
    freeze.add_argument("--output", type=Path, required=True)
    for action in ("infer", "analyze"):
        flow = subparsers.add_parser(action, help=f"{action} one model on the locked serial matrix")
        flow.add_argument("--model", choices=("Model01", "Model02", "Model03", "Model04"), required=True)
        flow.add_argument("--run-lock", type=Path, required=True)
        flow.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    report = subparsers.add_parser("report", help="generate paper artifacts from a released matrix")
    report.add_argument("--release-dir", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--extended", action="store_true", help="include frozen D01 validation and real-data appendix")
    report.add_argument("--run-lock", type=Path)
    report.add_argument("--run-root", type=Path, default=Path("artifacts/runs"))
    for action in (audit, freeze, subparsers.choices["infer"], subparsers.choices["analyze"], report):
        action.add_argument("--config", type=Path, default=Path("configs"))
        action.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    if args.command == "selftest":
        try:
            return _selftest()
        except AssertionError as exc:
            print(f"selftest FAILED: {exc}", file=sys.stderr)
            return 1
    if args.command is None:
        parser.print_usage(sys.stderr)
        return 2
    from .locks import canonical_json

    try:
        result = _run(args)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    print(canonical_json(result))
    return 0


def _run(args) -> dict:
    from . import workflow
    from .assets import load_data_locks, load_generation, verified_request_assets

    if args.command == "audit":
        if args.probe:
            return {"blind_fs_probe": workflow.blind_probe(args.probe)}
        locks, revision, method = load_data_locks(args.artifacts / "locks")
        models, _, gen = load_generation(args.config)
        payload = {
            "data_revision": revision, "cap_method": method, "generation_lock_hash": gen,
            "code_hash": workflow._code_hash(),
            "totals": {dataset: lock["totals"] for dataset, lock in locks.items()},
        }
        if args.model:
            requests = verified_request_assets(
                args.artifacts / "requests" / args.model, args.model,
                models[args.model]["model_lock_hash"], gen, locks,
            )
            payload["request_manifest"] = requests.manifest
        if args.raw_audit or args.candidate_out:
            from .data.rebuild import audit_raw

            rebuilt, _ = audit_raw(args.artifacts / "raw", args.book, cap_method=method)
            if rebuilt["data_revision"] != revision:
                raise ValueError("raw rebuild does not reproduce the frozen revision")
            groups = {} if args.candidate_out else None
            candidate, candidate_locks = audit_raw(
                args.artifacts / "raw", args.book,
                cap_method="protocol_pcg64", compare=args.artifacts / "locks", group_out=groups,
            )
            payload["pcg64_candidate"] = candidate
            if args.candidate_out:
                from .assets import object_hash

                args.candidate_out.mkdir(parents=True, exist_ok=False)
                output = args.candidate_out / "locks"
                for dataset, lock in candidate_locks.items():
                    workflow._write_once(output / (dataset + ".lock.json"), lock)
                workflow._write_once(output / "data_locks_summary.json", candidate)
                registry = {"data_revision": candidate["data_revision"], "groups_by_dataset": groups}
                registry["sha256"] = object_hash(registry)
                workflow._write_once(output / "private_group_registry.json", registry)
                payload["pcg64_candidate_path"] = str(args.candidate_out.absolute())
        return payload
    if args.command == "freeze":
        record = workflow.freeze(args.config, args.artifacts, args.evidence, args.output)
        return {"run_lock_sha256": record["run_lock_sha256"], "path": str(args.output)}
    if args.command in ("infer", "analyze"):
        action = workflow.infer if args.command == "infer" else workflow.analyze
        return action(args.config, args.artifacts, args.run_root.resolve(), args.run_lock, args.model)
    from .report import build_report

    manifest = args.release_dir / (
        "release_manifest_extended.json" if args.extended else "release_manifest.json"
    )
    if args.run_lock is not None:
        manifest = workflow.release(
            args.config, args.artifacts, args.run_root.resolve(), args.run_lock, args.release_dir,
            include_diagnostics=args.extended,
        )
    return build_report(manifest, args.output, config_dir=args.config)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
