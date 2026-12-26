"""Class-state diagnostic protocol and error-review evaluation.

Fit uses development Pilot and Reserve responses. Freeze uses that fit and
validation Pilot. Evaluation verifies the previously recorded plan digest
before scoring validation responses. The evaluator enforces file access.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from ..encoding import sha256_hex
from ..locks import canonical_json
from ..rand import derive_seed_u64, generator
from ..stats.decision import TIER_PLUGIN, build_utility, dp_solve
from ..stats.predict import PilotSummary
from .m01 import measure_panel

DEVELOPMENT_DATASETS = ("CLINC150", "BANKING77", "medmentions_full")
VALIDATION_FAMILIES = {
    "MASSIVE_enUS": "MASSIVE",
    "redocred": "Wikipedia",
    "maven": "Wikipedia",
}
MODEL_IDS = ("Model01", "Model02", "Model03", "Model04")
ETA_THRESHOLDS = (0.002, 0.005, 0.01)
TREE_LEAF_LIMITS = (2, 4, 6, 8, 12)
M0 = 12
B_MAX = 12
B_PER_CLASS = 6
MIN_TYPE_CLASSES = 5
MIN_TYPE_DATASETS = 2
FIT_TOL = 1e-12
ROOT_SEED = 20261210
STRATEGIES = ("word_kappa", "eta_sensitivity", "rule_tree", "continuous")
WORD_KAPPA = 0.5
WORD_PI_LOWER = 1.5
WORD_PI_UPPER = 2.0
WORD_TYPES = frozenset(("0", "1a", "1b", "2a", "2b", "3", "4a", "4b"))
WORD_THRESHOLD_GRID = (
    ("kappa", (0.4, WORD_KAPPA, 0.6)),
    ("pi_lower", (1.25, WORD_PI_LOWER, 1.75)),
    ("pi_upper", (1.75, WORD_PI_UPPER, 2.25)),
)
ERROR_STRATEGIES = ("candidate_priority", "pilot_legal_error", "uniform_random")
FEATURE_NAMES = (
    "recall", "certified", "plugin_g12",
    *(f"delta_{b}" for b in range(1, B_MAX + 1)),
    "eta", "pi", "precision", "inbound_errors", "outbound_errors", "kappa",
    "no_error", "invalid_rate", "other_models_zero_fraction",
)
PanelKey = tuple[str, str]
RowKey = tuple[str, str, str]
Curve = tuple[float, ...]


@dataclass(frozen=True)
class PilotFeature:
    dataset_id: str
    model_id: str
    label_id: str
    m: int
    c: int | None
    certified: bool | None
    n_predicted: int | None
    kappa: float | None
    pi: float | None
    other_models_zero_fraction: float | None
    plugin_g12: float | None
    plugin_delta: Curve | None  # b=1..12; zero is implicit at b=0
    precision: float | None = None
    inbound_errors: int | None = None
    outbound_errors: int | None = None
    invalid_count: int | None = None
    no_error: bool | None = None  # no outgoing legal wrong-label prediction
    top3: tuple[str, ...] = ()
    status: str = "ok"

    @property
    def key(self) -> RowKey:
        return (self.dataset_id, self.model_id, self.label_id)

    @property
    def eta(self) -> float | None:
        if self.plugin_delta is None:
            return None
        return max(0.0, max(d / b for b, d in enumerate(self.plugin_delta, 1)))

    @property
    def fit_ready(self) -> bool:
        return (
            self.m == M0 and self.status == "ok" and self.c is not None
            and self.certified is not None and self.plugin_g12 is not None
            and self.plugin_delta is not None
        )

    def numeric_features(self) -> tuple[float | int | bool | None, ...]:
        delta = (None,) * B_MAX if self.plugin_delta is None else self.plugin_delta
        return (
            self.c / self.m if self.m and self.c is not None else None,
            self.certified, self.plugin_g12, *delta, self.eta, self.pi,
            self.precision, self.inbound_errors, self.outbound_errors,
            self.kappa, self.no_error,
            self.invalid_count / self.m if self.m and self.invalid_count is not None else None,
            self.other_models_zero_fraction,
        )


@dataclass(frozen=True)
class _PanelCounts:
    predicted: Counter[str]
    hits: Counter[str]
    invalid: Counter[str]
    inbound: Counter[str]
    outbound: dict[str, Counter[str]]


def _count_panel(
    gold: Mapping[str, str], predictions: Mapping[str, str | None], registry: set[str],
) -> _PanelCounts | None:
    if predictions.keys() - gold.keys():
        raise ValueError("predictions include an instance outside the fixed panel")
    if any(p is not None and p not in registry for p in predictions.values()):
        raise ValueError("parsed prediction is outside the full label registry")
    if predictions.keys() != gold.keys():
        return None
    counts = _PanelCounts(Counter(), Counter(), Counter(), Counter(), defaultdict(Counter))
    for iid, label in gold.items():
        predicted = predictions[iid]
        if predicted is None:
            counts.invalid[label] += 1
            continue
        counts.predicted[predicted] += 1
        if predicted == label:
            counts.hits[label] += 1
        else:
            counts.inbound[predicted] += 1
            counts.outbound[label][predicted] += 1
    return counts


def build_pilot_features(
    dataset_id: str,
    label_ids: Sequence[str],
    gold_by_instance: Mapping[str, str],
    predictions_by_model: Mapping[str, Mapping[str, str | None]],
    *,
    required_models: Sequence[str] = MODEL_IDS,
) -> tuple[PilotFeature, ...]:
    """Build features on the common primary12 Pilot.

    Parsed outputs use label IDs. None counts a terminal invalid as a miss.
    A missing instance leaves the model's legal flows and Pilot unavailable.
    The output includes every registered label and predictions of unsupported labels.
    """
    registry = set(label_ids)
    labels = sorted(registry)
    models = sorted(set(required_models))
    if not labels or len(labels) != len(label_ids):
        raise ValueError("label_ids must be a nonempty full registry of unique IDs")
    if not models or len(models) != len(required_models):
        raise ValueError("required_models must have unique model IDs")
    if predictions_by_model.keys() - set(models):
        raise ValueError("predictions include a model outside the registered comparison")
    support = Counter(gold_by_instance.values())
    if support.keys() - registry or any(m != M0 for m in support.values()):
        raise ValueError("primary12 panel must have 12 items for each supported registered label")
    counts_by_model = {
        model: _count_panel(gold_by_instance, predictions_by_model.get(model, {}), registry)
        for model in models
    }
    compare_peers = len(models) >= 2 and all(cs is not None for cs in counts_by_model.values())
    eligible = {label: bool(support[label]) for label in labels}
    features = []
    for model, counts in counts_by_model.items():
        if counts is None:
            features.extend(
                PilotFeature(
                    dataset_id=dataset_id, model_id=model, label_id=label, m=support[label],
                    c=None, certified=None, n_predicted=None, kappa=None, pi=None,
                    other_models_zero_fraction=None, plugin_g12=None, plugin_delta=None,
                    status="infrastructure_incomplete",
                )
                for label in labels
            )
            continue
        measurement = measure_panel(
            {label: (counts.hits[label], support[label]) for label in labels}, labels, eligible,
        )
        summary = PilotSummary(
            np.asarray([row.c for row in measurement.rows], dtype=int),
            np.asarray([row.m for row in measurement.rows], dtype=int),
            np.asarray([row.eligible for row in measurement.rows], dtype=bool),
        )
        utilities = iter(build_utility(summary, "primary12", TIER_PLUGIN))
        for row in measurement.rows:
            label = row.label_id
            n_predicted = counts.predicted[label]
            to_counts = counts.outbound.get(label, Counter())
            top3 = tuple(sorted(to_counts, key=lambda dst: (-to_counts[dst], dst))[:3])
            outbound = sum(to_counts.values())
            g12 = delta = peers_zero = kappa = None
            if row.eligible:
                utility = next(utilities)
                g12 = float(utility[0])
                delta = tuple(float(v - g12) for v in utility[1:])
                kappa = sum(to_counts[dst] for dst in top3) / outbound if outbound else 0.0
                if compare_peers:
                    others = (cs for peer, cs in counts_by_model.items() if peer != model)
                    peers_zero = sum(cs.hits[label] == 0 for cs in others) / (len(models) - 1)
            features.append(PilotFeature(
                dataset_id=dataset_id, model_id=model, label_id=label,
                m=row.m, c=row.c, certified=row.passed, n_predicted=n_predicted, kappa=kappa,
                pi=n_predicted / row.m if row.eligible else None,
                other_models_zero_fraction=peers_zero, plugin_g12=g12, plugin_delta=delta,
                precision=row.c / n_predicted if n_predicted and row.eligible else None,
                inbound_errors=counts.inbound[label], outbound_errors=outbound,
                invalid_count=counts.invalid[label], no_error=outbound == 0 if row.eligible else None,
                top3=top3, status="ok" if row.eligible else "no_support",
            ))
    return tuple(features)


def _classify(
    row: PilotFeature, split_high: bool | None, pi_lower: float, pi_upper: float,
) -> str:
    if row.m == 0:
        return "no_support"
    if row.status != "ok" or row.c is None:
        return "unavailable"
    if row.n_predicted == 0:
        return "0"
    if row.c == 0:
        if row.n_predicted is None:
            return "unavailable"
        if row.other_models_zero_fraction is None:
            return "1"
        return "1a" if row.other_models_zero_fraction == 1.0 else "1b"
    if row.certified is None:
        return "unavailable"
    if not row.certified:
        if split_high is None:
            return "2"
        return "2a" if split_high else "2b"
    if row.pi is None:
        return "passed"
    if row.pi <= pi_lower:
        return "3"
    return "4a" if row.pi <= pi_upper else "4b"


def classify_word(
    row: PilotFeature, *, kappa: float = WORD_KAPPA,
    pi_lower: float = WORD_PI_LOWER, pi_upper: float = WORD_PI_UPPER,
) -> str:
    """Word 3.5.1. Optional threshold changes are used for descriptive sensitivity."""
    split = None if row.kappa is None else row.kappa > kappa
    return _classify(row, split, pi_lower, pi_upper)


def classify_eta(row: PilotFeature, threshold: float | None) -> str:
    """Card 06 alternative, with high gain strictly above the frozen threshold."""
    eta = row.eta
    split = None if eta is None or threshold is None else eta > threshold
    return _classify(row, split, WORD_PI_LOWER, WORD_PI_UPPER)


def _digest(value: object) -> str:
    return sha256_hex(canonical_json(value).encode("utf-8"))


def _phase_rows(
    rows: Iterable[PilotFeature], allowed: Sequence[str], phase: str,
) -> tuple[PilotFeature, ...]:
    ordered = tuple(sorted(rows, key=lambda row: row.key))
    if any(row.dataset_id not in allowed for row in ordered):
        raise ValueError(f"{phase} Pilot contains a dataset assigned to the other phase")
    if len({row.key for row in ordered}) != len(ordered):
        raise ValueError(f"duplicate {phase} Pilot keys")
    for row in ordered:
        if row.m not in (0, M0):
            raise ValueError(f"{phase} Pilot must use primary12")
        if row.fit_ready:
            curve = np.asarray(row.plugin_delta, dtype=float)
            if curve.shape != (B_MAX,) or not np.isfinite(curve).all() or not 0 <= row.plugin_g12 <= 1:
                raise ValueError(f"{phase} Pilot contains an invalid plug-in curve")
    return ordered


@dataclass(frozen=True)
class WordThresholdSensitivity:
    dataset_id: str
    model_id: str
    factor: str
    threshold: float
    original_class_counts: tuple[tuple[str, int], ...]
    class_counts: tuple[tuple[str, int], ...]
    n_comparable: int
    n_flipped: int
    flip_rate: float | None


def word_threshold_sensitivity(
    validation_pilot: Iterable[PilotFeature],
) -> tuple[WordThresholdSensitivity, ...]:
    """Vary one Word threshold at a time on validation Pilot.

    Flip rates count rows assigned to one of the eight original types.
    Counts also retain the unsupported, unavailable, and combined states.
    """
    panels = defaultdict(list)
    for row in _phase_rows(validation_pilot, tuple(VALIDATION_FAMILIES), "validation"):
        panels[row.dataset_id, row.model_id].append(row)
    result = []
    for (dataset, model), rows in panels.items():
        original = tuple(classify_word(row) for row in rows)
        reference_counts = tuple(sorted(Counter(original).items()))
        n_comparable = sum(old in WORD_TYPES for old in original)
        for factor, thresholds in WORD_THRESHOLD_GRID:
            for threshold in thresholds:
                changed = tuple(classify_word(row, **{factor: threshold}) for row in rows)
                n_flipped = sum(old in WORD_TYPES and old != new for old, new in zip(original, changed))
                result.append(WordThresholdSensitivity(
                    dataset, model, factor, threshold, reference_counts,
                    tuple(sorted(Counter(changed).items())), n_comparable, n_flipped,
                    n_flipped / n_comparable if n_comparable else None,
                ))
    return tuple(result)


def _responses(
    keys: Iterable[RowKey],
    supplied: Mapping[RowKey, Sequence[float] | None],
    phase: str,
) -> dict[RowKey, Curve]:
    if supplied.keys() - set(keys):
        raise ValueError(f"{phase} responses include an unassigned dataset, model or label key")
    result = {}
    for key, values in supplied.items():
        if values is None:
            continue
        curve = np.asarray(values, dtype=float)
        if curve.shape != (B_MAX,) or not np.isfinite(curve).all() or np.any(np.abs(curve) > 1.0):
            raise ValueError(f"{phase} response must contain 12 finite paired net changes in [-1, 1]")
        result[key] = tuple(float(v) for v in curve)
    return result


def _weights(keys: Sequence[RowKey]) -> np.ndarray:
    by_class = Counter((dataset, label) for dataset, _, label in keys)
    classes_by_dataset = Counter(dataset for dataset, _ in by_class)
    return np.array([
        1.0 / (len(classes_by_dataset) * classes_by_dataset[dataset] * by_class[dataset, label])
        for dataset, _, label in keys
    ])


def _support(keys: Iterable[RowKey]) -> tuple[int, int]:
    classes = {(dataset, label) for dataset, _, label in keys}
    return len(classes), len({dataset for dataset, _ in classes})


def _supported(keys: Iterable[RowKey]) -> bool:
    n_classes, n_datasets = _support(keys)
    return n_classes >= MIN_TYPE_CLASSES and n_datasets >= MIN_TYPE_DATASETS


def _typed_means(types: Sequence[str], keys: Sequence[RowKey], y: np.ndarray, w: np.ndarray) -> dict[str, Curve]:
    groups = defaultdict(list)
    for index, type_id in enumerate(types):
        groups[type_id].append(index)
    return {
        type_id: tuple(float(v) for v in np.average(y[indices], axis=0, weights=w[indices]))
        for type_id, indices in sorted(groups.items())
        if _supported(keys[i] for i in indices)
    }


def _clip(row: PilotFeature, curve: Sequence[float]) -> Curve:
    g12 = row.plugin_g12
    return tuple(float(v) for v in np.clip(curve, -g12, 1.0 - g12))


def _mae(predictions: Sequence[Curve], y: np.ndarray, w: np.ndarray) -> float:
    return float(np.average(np.abs(np.asarray(predictions) - y).mean(axis=1), weights=w))


@dataclass(frozen=True)
class _Ridge:
    means: Curve
    scales: Curve
    intercept: Curve
    coef: tuple[Curve, ...]

    def predict(self, features: np.ndarray) -> np.ndarray:
        return np.asarray(self.intercept) + ((features - self.means) / self.scales) @ self.coef


def _fit_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> _Ridge:
    means = np.average(x, axis=0, weights=w)
    centered = x - means
    scales = np.sqrt(np.average(centered ** 2, axis=0, weights=w))
    constant = np.ptp(x, axis=0) == 0
    scales[constant] = 1.0
    z = centered / scales
    z[:, constant] = 0.0
    intercept = np.average(y, axis=0, weights=w)
    weighted_z = z.T * w
    coef = np.linalg.solve(weighted_z @ z + np.eye(z.shape[1]), weighted_z @ (y - intercept))
    return _Ridge(
        tuple(float(v) for v in means), tuple(float(v) for v in scales),
        tuple(float(v) for v in intercept),
        tuple(tuple(float(v) for v in col) for col in coef),
    )


@dataclass(frozen=True)
class TreeLeaf:
    # Feature names are in FEATURE_NAMES, followed by the matching missing flags.
    path: tuple[tuple[int, float, bool], ...]  # feature, threshold, goes_left
    curve: Curve
    n_dataset_classes: int
    n_datasets: int


@dataclass(frozen=True)
class _Split:
    gain: float
    feature: int
    threshold: float
    left: np.ndarray
    right: np.ndarray


def _matrix(rows: Sequence[PilotFeature]) -> np.ndarray:
    return np.asarray([row.numeric_features() for row in rows], dtype=float)


def _medians(x: np.ndarray) -> Curve:
    medians = []
    for column in x.T:
        available = column[np.isfinite(column)]
        medians.append(float(np.median(available)) if len(available) else 0.0)
    return tuple(medians)


def _impute(x: np.ndarray, medians: Curve) -> np.ndarray:
    missing = ~np.isfinite(x)
    return np.column_stack((np.where(missing, medians, x), missing))


def _thresholds(x: np.ndarray) -> tuple[tuple[int, float], ...]:
    additional = {"eta": ETA_THRESHOLDS, "pi": (WORD_PI_LOWER, WORD_PI_UPPER), "kappa": (WORD_KAPPA,)}
    split_values = []
    for feature, column in enumerate(x.T):
        if np.ptp(column) == 0:
            continue
        values = set(np.quantile(column, (0.25, 0.5, 0.75)))
        if feature < len(FEATURE_NAMES):
            values.update(additional.get(FEATURE_NAMES[feature], ()))
        split_values.extend((feature, float(t)) for t in sorted(values))
    return tuple(split_values)


def _weighted_sse(y: np.ndarray, w: np.ndarray) -> float:
    residual = y - np.average(y, axis=0, weights=w)
    return float(w @ np.sum(residual ** 2, axis=1))


def _leaf_split(
    indices: np.ndarray,
    candidates: Sequence[tuple[int, float]],
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    keys: Sequence[RowKey],
) -> _Split | None:
    best = None
    total = _weighted_sse(y[indices], w[indices])
    for feature, threshold in candidates:
        goes_left = x[indices, feature] <= threshold
        left, right = indices[goes_left], indices[~goes_left]
        if not _supported(keys[i] for i in left) or not _supported(keys[i] for i in right):
            continue
        gain = total - _weighted_sse(y[left], w[left]) - _weighted_sse(y[right], w[right])
        if gain > (FIT_TOL if best is None else best.gain + FIT_TOL):
            best = _Split(gain, feature, threshold, left, right)
    return best


def _fit_tree(
    x: np.ndarray, y: np.ndarray, w: np.ndarray, keys: Sequence[RowKey], leaf_limit: int,
) -> tuple[TreeLeaf, ...]:
    if not _supported(keys):
        return ()
    candidates = _thresholds(x)
    indices = np.arange(len(x))
    leaves = [((), indices, _leaf_split(indices, candidates, x, y, w, keys))]
    while len(leaves) < leaf_limit:
        available = [(i, split) for i, (_, _, split) in enumerate(leaves) if split is not None]
        if not available:
            break
        best_gain = max(split.gain for _, split in available)
        pos, split = min(
            ((i, split) for i, split in available if split.gain >= best_gain - FIT_TOL),
            key=lambda item: (item[1].feature, item[1].threshold, item[0]),
        )
        path, _, _ = leaves[pos]
        children = []
        for goes_left, indices in ((True, split.left), (False, split.right)):
            child_path = path + ((split.feature, split.threshold, goes_left),)
            children.append((child_path, indices, _leaf_split(indices, candidates, x, y, w, keys)))
        leaves[pos:pos + 1] = children
    result = []
    for path, indices, _ in leaves:
        n_classes, n_datasets = _support(keys[i] for i in indices)
        response = tuple(float(v) for v in np.average(y[indices], axis=0, weights=w[indices]))
        result.append(TreeLeaf(path, response, n_classes, n_datasets))
    return tuple(result)


def _tree_predict(tree: tuple[TreeLeaf, ...], x: np.ndarray) -> tuple[str, Curve | None]:
    for index, leaf in enumerate(tree, 1):
        if all((x[feature] <= threshold) == goes_left for feature, threshold, goes_left in leaf.path):
            return f"leaf_{index}", leaf.curve
    return "unavailable", None


def _choose_development_rules(
    folds: Sequence[tuple[tuple[PilotFeature, ...], tuple[PilotFeature, ...]]],
    outcomes: Mapping[RowKey, Curve],
) -> tuple[float, int]:
    eta_errors = {threshold: [] for threshold in ETA_THRESHOLDS}
    tree_errors = {limit: [] for limit in TREE_LEAF_LIMITS}
    for train, held in folds:
        train_keys = tuple(row.key for row in train)
        held_keys = tuple(row.key for row in held)
        w_train, w_held = _weights(train_keys), _weights(held_keys)
        y_train = np.array([outcomes[k] for k in train_keys])
        y_held = np.array([outcomes[k] for k in held_keys])
        for threshold in ETA_THRESHOLDS:
            curves = _typed_means(
                [classify_eta(row, threshold) for row in train], train_keys, y_train, w_train,
            )
            predicted = [
                _clip(row, curves.get(classify_eta(row, threshold), row.plugin_delta))
                for row in held
            ]
            eta_errors[threshold].append(_mae(predicted, y_held, w_held))
        x_train = _matrix(train)
        medians = _medians(x_train)
        x_train = _impute(x_train, medians)
        x_held = _impute(_matrix(held), medians)
        for limit in TREE_LEAF_LIMITS:
            tree = _fit_tree(x_train, y_train, w_train, train_keys, limit)
            predicted = [
                _clip(row, _tree_predict(tree, x)[1] or row.plugin_delta)
                for row, x in zip(held, x_held)
            ]
            tree_errors[limit].append(_mae(predicted, y_held, w_held))
    best_eta = min(sum(errors) for errors in eta_errors.values())
    best_tree = min(sum(errors) for errors in tree_errors.values())
    eta = next(t for t, errors in eta_errors.items() if sum(errors) <= best_eta + FIT_TOL)
    limit = next(k for k, errors in tree_errors.items() if sum(errors) <= best_tree + FIT_TOL)
    return eta, limit


@dataclass(frozen=True)
class TriageFit:
    training_status: str
    development_sha256: str
    eta_threshold: float | None = None
    tree_leaf_limit: int | None = None
    feature_medians: Curve = ()
    word_types: tuple[tuple[str, Curve], ...] = ()
    eta_types: tuple[tuple[str, Curve], ...] = ()
    tree: tuple[TreeLeaf, ...] = ()
    ridge: _Ridge | None = None

    @property
    def sha256(self) -> str:
        return _digest(asdict(self))


def fit_triage(
    development: Iterable[PilotFeature],
    development_outcomes: Mapping[RowKey, Sequence[float] | None],
) -> TriageFit:
    """Give each development dataset and each class within it equal weight.

    Ridge uses lambda=1 against normalized weights. Eta and tree tuning use
    leave-one-development-dataset-out MAE, with ties going to the smaller value.
    """
    rows = _phase_rows(development, DEVELOPMENT_DATASETS, "development")
    eligible = tuple(row for row in rows if row.m == M0)
    keys = tuple(row.key for row in eligible)
    outcomes = _responses(keys, development_outcomes, "development")
    fingerprint = _digest({
        "pilot": [asdict(row) for row in rows],
        "outcomes": [[list(key), outcomes[key]] for key in sorted(outcomes)],
    })
    if (
        {row.dataset_id for row in eligible} != set(DEVELOPMENT_DATASETS)
        or not all(row.fit_ready for row in eligible)
        or len(outcomes) != len(eligible)
    ):
        return TriageFit("development_incomplete", fingerprint)
    folds = tuple((
        tuple(row for row in eligible if row.dataset_id != held),
        tuple(row for row in eligible if row.dataset_id == held),
    ) for held in DEVELOPMENT_DATASETS)
    eta, leaf_limit = _choose_development_rules(folds, outcomes)
    w = _weights(keys)
    y = np.array([outcomes[k] for k in keys])
    x = _matrix(eligible)
    medians = _medians(x)
    x = _impute(x, medians)
    return TriageFit(
        training_status="ok", development_sha256=fingerprint,
        eta_threshold=eta, tree_leaf_limit=leaf_limit, feature_medians=medians,
        word_types=tuple(_typed_means([classify_word(row) for row in eligible], keys, y, w).items()),
        eta_types=tuple(_typed_means([classify_eta(row, eta) for row in eligible], keys, y, w).items()),
        tree=_fit_tree(x, y, w, keys, leaf_limit), ridge=_fit_ridge(x, y, w),
    )


@dataclass(frozen=True)
class FrozenRow:
    label_id: str
    m: int
    type_id: str
    prediction: Curve | None
    fallback: bool
    b: int | None


@dataclass(frozen=True)
class FrozenCell:
    dataset_id: str
    model_id: str
    strategy: str
    status: str
    budget: int | None
    rows: tuple[FrozenRow, ...]


@dataclass(frozen=True)
class ErrorSelection:
    strategy: str
    labels: tuple[str, ...] | None
    pilot_top3: tuple[tuple[str, str], ...] | None
    status: str


@dataclass(frozen=True)
class ErrorPlan:
    dataset_id: str
    model_id: str
    label_ids: tuple[str, ...]
    eligible_labels: tuple[str, ...]
    status: str
    selections: tuple[ErrorSelection, ...]


@dataclass(frozen=True)
class TargetPanel:
    """Fixed primary Target12 gold map and terminal parsed predictions."""

    gold_by_instance: Mapping[str, str]
    predictions_by_instance: Mapping[str, str | None]


def _error_count(row: PilotFeature) -> int:
    return row.inbound_errors + row.outbound_errors


def _error_priority(row: PilotFeature, gamma: float) -> tuple[int, int, str]:
    if row.pi > 2.0:
        group = 0
    elif row.eta < gamma and row.kappa > 0.5:
        group = 1
    else:
        group = 2
    return group, -_error_count(row), row.label_id


def _freeze_errors(panel: Sequence[PilotFeature], status: str, gamma: float | None) -> ErrorPlan:
    dataset, model, _ = panel[0].key
    labels = tuple(r.label_id for r in panel)
    eligible = tuple(r for r in panel if r.m > 0)
    selection_size = min(10, len(eligible))
    rankings = {}
    if status == "ok":
        seed = derive_seed_u64(ROOT_SEED, "random_strategy", dataset, "target", "__panel__", 0)
        indices = generator(seed).permutation(len(eligible))[:selection_size]
        rankings["uniform_random"] = [eligible[i] for i in indices]
        have_errors = all(r.inbound_errors is not None and r.outbound_errors is not None for r in eligible)
        if have_errors:
            rankings["pilot_legal_error"] = sorted(eligible, key=lambda r: (-_error_count(r), r.label_id))
            if gamma is not None and all(r.pi is not None and r.kappa is not None for r in eligible):
                rankings["candidate_priority"] = sorted(eligible, key=lambda r: _error_priority(r, gamma))

    selections = []
    for strategy in ERROR_STRATEGIES:
        selected = rankings.get(strategy)
        if selected is None:
            reason = status if status != "ok" else "pilot_features_incomplete"
            if status == "ok" and strategy == "candidate_priority" and gamma is None:
                reason = "development_incomplete"
            selections.append(ErrorSelection(strategy, None, None, reason))
            continue
        chosen = selected[:selection_size]
        edges = None
        if all(row.outbound_errors is not None for row in chosen):
            edges = tuple(sorted((r.label_id, target) for r in chosen for target in r.top3))
        selections.append(ErrorSelection(strategy, tuple(r.label_id for r in chosen), edges, "ok"))
    return ErrorPlan(dataset, model, labels, tuple(r.label_id for r in eligible), status, tuple(selections))


@dataclass(frozen=True)
class FrozenValidation:
    protocol: str
    fit_sha256: str
    validation_pilot_sha256: str
    training_status: str
    eta_threshold: float | None
    tree_leaf_limit: int | None
    tree_n_leaves: int
    cells: tuple[FrozenCell, ...]
    error_plans: tuple[ErrorPlan, ...]
    word_threshold_sensitivity: tuple[WordThresholdSensitivity, ...]

    def canonical_json(self) -> str:
        return canonical_json(asdict(self))

    @property
    def sha256(self) -> str:
        return _digest(asdict(self))


def _strategy_curve(
    fit: TriageFit,
    typed: Mapping[str, Curve],
    row: PilotFeature,
    strategy: str,
    x: np.ndarray | None,
) -> tuple[str, Curve | None, bool]:
    if strategy == "word_kappa":
        type_id = classify_word(row)
        estimated = typed.get(type_id)
    elif strategy == "eta_sensitivity":
        type_id = classify_eta(row, fit.eta_threshold)
        estimated = typed.get(type_id)
    elif row.fit_ready and strategy == "rule_tree" and x is not None:
        type_id, estimated = _tree_predict(fit.tree, x)
    elif row.fit_ready and strategy == "continuous":
        type_id = "continuous"
        estimated = fit.ridge.predict(x) if fit.ridge is not None else None
    else:
        type_id = "no_support" if row.m == 0 else "unavailable"
        estimated = None
    if not row.fit_ready:
        return type_id, None, False
    if estimated is None:
        return type_id, _clip(row, row.plugin_delta), True
    return type_id, _clip(row, estimated), False


def freeze_validation(fit: TriageFit, validation: Iterable[PilotFeature]) -> FrozenValidation:
    """Freeze validation types, exact-cost plans and error priorities from Pilot.

    Record canonical_json and sha256 before opening validation Reserve or Target.
    """
    rows = _phase_rows(validation, tuple(VALIDATION_FAMILIES), "validation")
    by_panel = defaultdict(list)
    for row in rows:
        by_panel[row.dataset_id, row.model_id].append(row)
    cells = []
    error_plans = []
    word_types, eta_types = dict(fit.word_types), dict(fit.eta_types)
    for (dataset, model), panel in by_panel.items():
        eligible = [r for r in panel if r.m > 0]
        ready = bool(eligible) and all(r.fit_ready for r in eligible)
        status = "ok" if ready else ("pilot_incomplete" if eligible else "no_evaluable_labels")
        budget = B_PER_CLASS * len(eligible) if ready else None
        error_plans.append(_freeze_errors(panel, status, fit.eta_threshold))
        x_by_label = {}
        if fit.feature_medians and ready:
            x_by_label = dict(zip(
                (r.label_id for r in eligible),
                _impute(_matrix(eligible), fit.feature_medians),
            ))
        for strategy in STRATEGIES:
            typed = word_types if strategy == "word_kappa" else eta_types
            curves = {
                r.label_id: _strategy_curve(fit, typed, r, strategy, x_by_label.get(r.label_id))
                for r in panel
            }
            planned = {}
            if ready:
                utility = np.asarray([
                    (r.plugin_g12, *(r.plugin_g12 + d for d in curves[r.label_id][1]))
                    for r in eligible
                ])
                allocation = dp_solve(np.clip(utility, 0.0, 1.0), budget, B_MAX)
                planned = {r.label_id: b for r, b in zip(eligible, allocation.b)}
            cells.append(FrozenCell(
                dataset, model, strategy, status, budget,
                tuple(
                    FrozenRow(
                        r.label_id, r.m,
                        *(curves[r.label_id] if ready else (curves[r.label_id][0], None, False)),
                        0 if r.m == 0 else planned.get(r.label_id),
                    )
                    for r in panel
                ),
            ))
    return FrozenValidation(
        "tacl-r1.1", fit.sha256, _digest([asdict(row) for row in rows]),
        fit.training_status, fit.eta_threshold, fit.tree_leaf_limit, len(fit.tree),
        tuple(cells), tuple(error_plans), word_threshold_sensitivity(rows),
    )


def _verify_plan(frozen: FrozenValidation, expected_sha256: str) -> None:
    if frozen.sha256 != expected_sha256:
        raise ValueError("validation seal does not match the recorded plan")
    for cell in frozen.cells:
        if cell.status != "ok":
            continue
        eligible = tuple(r for r in cell.rows if r.m > 0)
        if (
            cell.budget != B_PER_CLASS * len(eligible)
            or any(r.b is None or not 0 <= r.b <= B_MAX for r in eligible)
            or any(r.b != 0 for r in cell.rows if r.m == 0)
            or sum(r.b for r in eligible) != cell.budget
        ):
            raise ValueError("validation seal contains a plan with inconsistent cost")


def _curve_summary(
    keys: Sequence[RowKey], predictions: Sequence[Curve], actual: Mapping[RowKey, Curve],
) -> dict:
    paired = [(key, prediction) for key, prediction in zip(keys, predictions) if key in actual]
    if not paired:
        return {
            "n_scored": 0, "mae": None, "direction_agreement": None,
            "predicted_delta": None, "observed_delta": None,
        }
    paired_keys, curves = zip(*paired)
    w = _weights(paired_keys)
    p = np.asarray(curves)
    y = np.asarray([actual[key] for key in paired_keys])
    sign_p = np.sign(np.where(np.abs(p) <= FIT_TOL, 0.0, p))
    sign_y = np.sign(np.where(np.abs(y) <= FIT_TOL, 0.0, y))
    return {
        "n_scored": len(paired),
        "mae": _mae(curves, y, w),
        "direction_agreement": float(np.average((sign_p == sign_y).mean(axis=1), weights=w)),
        "predicted_delta": np.average(p, axis=0, weights=w).tolist(),
        "observed_delta": np.average(y, axis=0, weights=w).tolist(),
    }


def _panel_net(cell: FrozenCell, curves: Mapping[RowKey, Curve]) -> float | None:
    selected = [(r.b, (cell.dataset_id, cell.model_id, r.label_id)) for r in cell.rows if r.b]
    if cell.status != "ok" or any(key not in curves for _, key in selected):
        return None
    return float(sum(curves[key][b - 1] for b, key in selected))


def _validation_strategy(
    cells: Sequence[FrozenCell], outcomes: Mapping[RowKey, Curve], primary: Mapping[RowKey, Curve],
) -> dict:
    groups = defaultdict(list)
    panels = []
    typed_rows = []
    for cell in cells:
        expected = _panel_net(cell, outcomes)
        primary_net = _panel_net(cell, primary)
        status = cell.status if cell.status != "ok" else ("scored" if expected is not None else "reserve_incomplete")
        panels.append({
            "dataset_id": cell.dataset_id, "model_id": cell.model_id, "status": status,
            "budget": cell.budget, "k_full": len(cell.rows),
            "k_eligible": sum(row.m > 0 for row in cell.rows),
            "net_expected": expected,
            "net_primary": None if primary_net is None else int(primary_net),
            "net_predicted": sum(row.prediction[row.b - 1] for row in cell.rows if row.b)
            if cell.status == "ok" else None,
        })
        for row in cell.rows:
            key = (cell.dataset_id, cell.model_id, row.label_id)
            groups[row.type_id].append((key, row))
            if row.prediction is not None:
                typed_rows.append((key, row))

    types = []
    for type_id, members in sorted(groups.items()):
        ready = [(key, row) for key, row in members if row.prediction is not None]
        member_keys = [key for key, _ in members]
        scored_families = {
            VALIDATION_FAMILIES[key[0]] for key, row in ready if key in outcomes and not row.fallback
        }
        types.append({
            "type_id": type_id,
            "n_dataset_classes": _support(member_keys)[0],
            "n_source_families": len({VALIDATION_FAMILIES[key[0]] for key in member_keys}),
            "n_scored_source_families": len(scored_families),
            "n_rows": len(members),
            "n_fallback": sum(row.fallback for _, row in ready),
            "status": "comparison_supported" if len(scored_families) >= 2 else "descriptive_only",
            **_curve_summary([key for key, _ in ready], [row.prediction for _, row in ready], outcomes),
        })
    return {
        **_curve_summary(
            [key for key, _ in typed_rows], [row.prediction for _, row in typed_rows], outcomes,
        ),
        "types": types,
        "panels": panels,
    }


def _error_metrics(
    selection: ErrorSelection, counts: _PanelCounts | None, available_status: str,
) -> dict:
    status = selection.status if selection.status != "ok" else available_status
    inbound = outbound = inbound_share = outbound_share = recurred = recurrence = None
    pilot_edges = None if selection.pilot_top3 is None else len(selection.pilot_top3)
    if counts is not None and selection.labels is not None:
        legal_errors = sum(counts.inbound.values())
        inbound = sum(counts.inbound[label] for label in selection.labels)
        outbound = sum(sum(counts.outbound.get(label, {}).values()) for label in selection.labels)
        if legal_errors:
            inbound_share = inbound / legal_errors
            outbound_share = outbound / legal_errors
        if selection.pilot_top3 is not None:
            recurred = sum(
                counts.outbound.get(gold, {}).get(predicted, 0) > 0
                for gold, predicted in selection.pilot_top3
            )
            if pilot_edges and legal_errors:
                recurrence = recurred / pilot_edges
    return {
        "status": status, "inbound_count": inbound, "outbound_count": outbound,
        "inbound_coverage": inbound_share, "outbound_coverage": outbound_share,
        "pilot_top3_edges": pilot_edges, "recurrent_edges": recurred, "edge_recurrence": recurrence,
    }


def _score_errors(
    frozen: FrozenValidation, target_panels: Mapping[PanelKey, TargetPanel] | None,
) -> dict:
    plans = {(p.dataset_id, p.model_id): p for p in frozen.error_plans}
    target = {} if target_panels is None else target_panels
    if target.keys() - plans.keys():
        raise ValueError("Target responses include a cell outside the frozen validation plans")
    panels = []
    for key, plan in plans.items():
        counts = None
        if plan.status != "ok":
            status = plan.status
        elif key not in target:
            status = "awaiting_target" if target_panels is None else "target_incomplete"
        else:
            panel = target[key]
            if Counter(panel.gold_by_instance.values()) != {label: M0 for label in plan.eligible_labels}:
                raise ValueError("Target12 must use the same eligible labels as the frozen Pilot")
            counts = _count_panel(panel.gold_by_instance, panel.predictions_by_instance, set(plan.label_ids))
            status = "scored" if counts is not None else "target_incomplete"
        panels.append({
            "dataset_id": key[0], "model_id": key[1], "status": status,
            "k_eligible": len(plan.eligible_labels), "selection_size": min(10, len(plan.eligible_labels)),
            "target_legal_errors": None if counts is None else sum(counts.inbound.values()),
            "target_invalid_count": None if counts is None else sum(counts.invalid.values()),
            "strategies": {s.strategy: _error_metrics(s, counts, status) for s in plan.selections},
        })
    scored = panels and all(panel["status"] == "scored" for panel in panels)
    status = "scored" if scored else ("awaiting_target" if target_panels is None else "target_incomplete")
    return {"status": status, "panels": panels}


def evaluate_error_investigation(
    frozen: FrozenValidation,
    target_panels: Mapping[PanelKey, TargetPanel],
    *,
    expected_sha256: str,
) -> dict:
    """Evaluate frozen Pilot priorities on independently selected primary Target12."""
    _verify_plan(frozen, expected_sha256)
    return _score_errors(frozen, target_panels)


def evaluate_validation(
    frozen: FrozenValidation,
    outcomes: Mapping[RowKey, Sequence[float] | None],
    *,
    expected_sha256: str,
    primary_outcomes: Mapping[RowKey, Sequence[int] | None] | None = None,
    target_panels: Mapping[PanelKey, TargetPanel] | None = None,
) -> dict:
    """Release aggregate comparisons without class IDs after verifying the seal.

    Outcomes have 12 paired Reserve delta means per supported class. Optional
    primary_outcomes supplies one-draw paired changes in {-1,0,1}.
    """
    _verify_plan(frozen, expected_sha256)
    panel_keys = {
        (cell.dataset_id, cell.model_id, r.label_id)
        for cell in frozen.cells for r in cell.rows if r.m > 0
    }
    actual = _responses(panel_keys, outcomes, "validation")
    primary = _responses(panel_keys, primary_outcomes or {}, "validation primary")
    if any(v not in (-1.0, 0.0, 1.0) for curve in primary.values() for v in curve):
        raise ValueError("validation primary responses must be paired integer changes")
    strategies = {
        strategy: _validation_strategy(
            [cell for cell in frozen.cells if cell.strategy == strategy], actual, primary,
        )
        for strategy in STRATEGIES
    }
    all_scored = panel_keys and len(actual) == len(panel_keys)
    all_ready = all(cell.status == "ok" for cell in frozen.cells)
    return {
        "status": "candidate_comparison" if all_scored and all_ready else "validation_incomplete",
        "training_status": frozen.training_status, "plan_sha256": frozen.sha256,
        "eta_threshold": frozen.eta_threshold, "tree_leaf_limit": frozen.tree_leaf_limit,
        "tree_n_leaves": frozen.tree_n_leaves, "strategies": strategies,
        "error_investigation": _score_errors(frozen, target_panels),
        "word_threshold_sensitivity": [asdict(row) for row in frozen.word_threshold_sensitivity],
    }


def _pilot_from_payload(raw: Mapping) -> PilotFeature:
    fields = dict(raw)
    if fields.get("plugin_delta") is not None:
        fields["plugin_delta"] = tuple(fields["plugin_delta"])
    if "top3" in fields:
        fields["top3"] = tuple(fields["top3"])
    return PilotFeature(**fields)


def _responses_from_payload(records: Iterable[Mapping]) -> dict[RowKey, Sequence[float] | None]:
    outcomes = {}
    for record in records:
        if set(record) != {"dataset_id", "model_id", "label_id", "delta"}:
            raise ValueError("response payload row requires dataset_id, model_id, label_id and delta")
        key = (record["dataset_id"], record["model_id"], record["label_id"])
        if key in outcomes:
            raise ValueError("duplicate response payload key")
        outcomes[key] = record["delta"]
    return outcomes


def plan_validation_payload(payload: Mapping) -> dict:
    """Run the three-field JSON protocol in the isolated appendix worker.

    development and validation contain asdict(PilotFeature) rows.
    development_outcomes contains dataset_id/model_id/label_id/delta records.
    """
    if set(payload) != {"development", "development_outcomes", "validation"}:
        raise ValueError("worker payload requires development, development_outcomes and validation only")
    fit = fit_triage(
        (_pilot_from_payload(row) for row in payload["development"]),
        _responses_from_payload(payload["development_outcomes"]),
    )
    frozen = freeze_validation(fit, (_pilot_from_payload(row) for row in payload["validation"]))
    return {
        "fit": asdict(fit), "fit_sha256": fit.sha256, "feature_names": FEATURE_NAMES,
        "plan": asdict(frozen), "plan_sha256": frozen.sha256,
    }


def frozen_validation_from_payload(payload: Mapping, *, expected_sha256: str) -> FrozenValidation:
    """Restore a plan only if its canonical JSON matches the previously recorded seal."""
    if _digest(dict(payload)) != expected_sha256:
        raise ValueError("validation seal does not match the recorded payload")
    cells = []
    for cell in payload["cells"]:
        rows = tuple(FrozenRow(
            **{**r, "prediction": None if r["prediction"] is None else tuple(r["prediction"])},
        ) for r in cell["rows"])
        cells.append(FrozenCell(**{**cell, "rows": rows}))
    error_plans = []
    for plan in payload["error_plans"]:
        selections = tuple(
            ErrorSelection(
                s["strategy"], None if s["labels"] is None else tuple(s["labels"]),
                None if s["pilot_top3"] is None else tuple(tuple(edge) for edge in s["pilot_top3"]),
                s["status"],
            )
            for s in plan["selections"]
        )
        error_plans.append(ErrorPlan(**{
            **plan, "label_ids": tuple(plan["label_ids"]),
            "eligible_labels": tuple(plan["eligible_labels"]), "selections": selections,
        }))
    sensitivity = tuple(WordThresholdSensitivity(**{
        **row, "original_class_counts": tuple(tuple(item) for item in row["original_class_counts"]),
        "class_counts": tuple(tuple(item) for item in row["class_counts"]),
    }) for row in payload["word_threshold_sensitivity"])
    frozen = FrozenValidation(**{
        **payload, "cells": tuple(cells), "error_plans": tuple(error_plans),
        "word_threshold_sensitivity": sensitivity,
    })
    _verify_plan(frozen, expected_sha256)
    return frozen
