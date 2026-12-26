"""Real-data appendix on locked Pilot/Target outputs; never used in planning."""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import hypergeom

from ..rand import derive_seed_u64, generator
from ..roles import permuted_prefix
from ..stats.binomial import k_star, power, tau
from .triage_flow import pilot_gold


def _ward_labels(rows: np.ndarray) -> np.ndarray:
    """Embed square-root Jensen–Shannon distances before Euclidean Ward."""
    distance = squareform(pdist(rows, metric="jensenshannon"))
    size = len(rows)
    center = np.eye(size) - np.ones((size, size)) / size
    gram = -.5 * center @ np.square(distance) @ center
    values, vectors = np.linalg.eigh(gram)
    if values.min() < -1e-8:
        raise ValueError("Jensen–Shannon embedding failed Euclidean verification")
    positive = values > 1e-12
    if not positive.any():
        return np.ones(size, dtype=int)
    coords = vectors[:, positive] * np.sqrt(values[positive])
    return fcluster(linkage(coords, method="ward"), min(4, size), criterion="maxclust")


def confusion_sensitivity(
    lock: dict, pilot: dict, target: dict, *, root_seed: int, repeats: int,
) -> dict:
    """Group Pilot confusions; evaluate the fixed groups on same-source hidden Target."""
    registry = sorted(
        (row for row in lock["label_registry"] if row["k_full_member"]),
        key=lambda row: row["label_id"],
    )
    ids = [row["label_id"] for row in registry]
    index = {row["canonical_name"]: i for i, row in enumerate(registry)}
    positions = {label: i for i, label in enumerate(ids)}
    ref, alpha = tau(.05, 24), .025 / len(ids)
    k12, k24 = (k_star(n, ref, alpha) for n in (12, 24))
    gold = pilot_gold(lock, root_seed)
    code = np.zeros((len(ids), len(ids)), dtype=int)
    pilot_hits = np.zeros(len(ids), dtype=int)
    for instance, label in gold.items():
        row = pilot[instance]
        source = positions[label]
        pilot_hits[source] += row.hit
        destination = index.get(row.parsed_label)
        if destination is not None and destination != source:
            code[source, destination] += 1
    eligible = lock["inventory"]["target"]
    supported = [i for i, label in enumerate(ids) if label in eligible and code[i].sum() >= 3]
    if len(supported) < 2:
        return {"status": "insufficient_confusion_support", "supported_labels": len(supported)}
    probabilities = code[supported] / code[supported].sum(axis=1, keepdims=True)
    groups = _ward_labels(probabilities)
    predicted_v = []
    exact_target = []
    target_draws = np.zeros((repeats, len(supported)), dtype=float)
    flips = np.zeros_like(target_draws)
    for col, i in enumerate(supported):
        label = ids[i]
        members = sorted(eligible[label])
        hit = np.array([target[instance].hit for instance in members], dtype=int)
        predicted_v.append(power(24, pilot_hits[i] / 12, k24))
        exact_target.append(float(hypergeom.sf(k24 - 1, len(hit), hit.sum(), 24)))
        for draw in range(repeats):
            seed = derive_seed_u64(root_seed, "target_reference", lock["dataset_id"], "target", label, draw + 1)
            order = generator(seed).permutation(len(members))[:24]
            target_draws[draw, col] = hit[order].sum() >= k24
            flips[draw, col] = (hit[order[:12]].sum() >= k12) != (pilot_hits[i] >= k12)
    table = []
    for group in sorted(set(groups)):
        selected = np.flatnonzero(groups == group)
        counts = target_draws[:, selected].mean(axis=1)
        table.append({
            "group": int(group), "labels": [ids[supported[col]] for col in selected],
            "group_plugin_V24": float(np.mean(np.asarray(predicted_v)[selected])),
            "group_target_exact_finite_reference": float(np.mean(np.asarray(exact_target)[selected])),
            "group_target_conditional_replay_quantiles": np.quantile(counts, [.025, .975]).tolist(),
            "same_size_certification_flip": float(flips[:, selected].mean()),
        })
    return {"status": "complete", "supported_labels": len(supported), "groups": table}


def shared_group_influence(
    lock: dict, target: dict, group_by_instance: dict, *, root_seed: int,
) -> dict:
    """Delete one shared source group and refill from the same per-class order."""
    ref = tau(.05, 24)
    k_full = sum(row["k_full_member"] for row in lock["label_registry"])
    threshold = k_star(24, ref, .025 / k_full)
    orders = {}
    original = {}
    shared = {}
    for label, ids in lock["inventory"]["target"].items():
        seed = derive_seed_u64(root_seed, "primary", lock["dataset_id"], "target", label, 0)
        order = permuted_prefix(ids, seed, min(25, len(ids)))
        orders[label] = order
        original[label] = sum(target[item].hit for item in order[:24]) >= threshold
        for item in order[:24]:
            shared.setdefault(group_by_instance[item], []).append((label, item))
    changes = []
    for group, members in shared.items():
        if len(members) < 2:
            continue
        if any(len(orders[label]) < 25 for label, _ in members):
            changes.append({"n_classes": len(members), "net_change": None})
            continue
        total = 0
        for label, item in members:
            replacement = orders[label][:24].copy()
            replacement[replacement.index(item)] = orders[label][24]
            passed = sum(target[row].hit for row in replacement) >= threshold
            total += int(passed) - int(original[label])
        changes.append({"n_classes": len(members), "net_change": total})
    return {
        "status": "complete" if changes else "no_shared_groups_in_primary",
        "method": "delete_shared_group_and_refill_fixed_quota",
        "n_groups": len(changes),
        "n_nonreplaceable": sum(row["net_change"] is None for row in changes),
        "net_changes": [row["net_change"] for row in changes if row["net_change"] is not None],
    }
