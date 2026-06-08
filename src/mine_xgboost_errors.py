from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EEGCODEX_ROOT = (REPO_ROOT.parent / "eegcodex").resolve()
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "xgboost_eoi_errors"
LOCAL_PATH_PLACEHOLDER = "<local-path>"


@dataclass(frozen=True)
class ErrorRecord:
    error_type: str
    split: str
    split_row: int
    global_index: int
    hdf5_row: int
    rel_path: str
    source_path: str
    true_label: str
    pred_label: str
    prob_spike: float
    class_id: int
    class_name: str
    recording_id: str
    start_sample: int
    end_sample: int
    sfreq_hz: float
    hdf5_file: str


def _add_eegcodex_to_path(eegcodex_root: Path) -> None:
    src_path = eegcodex_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _public_path(path: Path | str | None, *, label: str = LOCAL_PATH_PLACEHOLDER) -> str | None:
    if path is None:
        return None

    resolved = Path(path).expanduser().resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return label


def _public_record(record: ErrorRecord) -> dict[str, Any]:
    row = asdict(record)
    row["source_path"] = record.rel_path
    return row


def _parse_vepiset_filename(rel_path: str) -> dict[str, Any]:
    path = Path(rel_path)
    class_name = path.parent.name
    stem = path.stem
    left, _, class_id_text = stem.partition("__")
    recording_id = left
    start_sample = -1
    end_sample = -1
    sfreq_hz = 500.0

    parts = left.rsplit("_", 3)
    if len(parts) == 4:
        recording_id = parts[0]
        try:
            start_sample = int(parts[1])
            end_sample = int(parts[2])
            sfreq_hz = float(parts[3])
        except ValueError:
            start_sample = -1
            end_sample = -1
            sfreq_hz = 500.0

    try:
        class_id = int(class_id_text)
    except ValueError:
        class_id = 0 if class_name == "Non-IED" else -1

    return {
        "class_id": class_id,
        "class_name": class_name,
        "recording_id": recording_id,
        "start_sample": start_sample,
        "end_sample": end_sample,
        "sfreq_hz": sfreq_hz,
    }


def _load_index(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    required = ("ids", "rel_paths", "y", "train_idx", "val_idx", "test_idx")
    missing = [key for key in required if key not in data]
    if missing:
        raise RuntimeError(f"Index file {path} is missing keys: {missing}")
    return {key: np.asarray(data[key]) for key in required}


def _load_raw_window(path: Path) -> np.ndarray:
    X = np.load(path)
    if not isinstance(X, np.ndarray) or X.ndim != 2:
        raise RuntimeError(f"Expected 2D VEPiSET window at {path}, got {getattr(X, 'shape', None)}")
    if X.shape[0] == 29:
        out = X
    elif X.shape[1] == 29:
        out = X.T
    else:
        raise RuntimeError(f"Expected 29-channel VEPiSET window at {path}, got {X.shape}")

    target_samples = 2000
    if out.shape[1] < target_samples:
        total_pad = target_samples - out.shape[1]
        left = total_pad // 2
        right = total_pad - left
        out = np.pad(out, ((0, 0), (left, right)), mode="constant", constant_values=0.0)
    return np.asarray(out, dtype=np.float32)


def _string_array(values: Iterable[Any]) -> np.ndarray:
    return np.asarray([str(value) for value in values], dtype=object)


def _write_error_hdf5(
    *,
    output_path: Path,
    error_type: str,
    records: list[ErrorRecord],
    run_metadata: dict[str, Any],
) -> None:
    from eegcodex.tabular import VEPISET_CH_NAMES

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        first = _load_raw_window(Path(records[0].source_path))
        eeg_shape = (len(records),) + tuple(first.shape)
    else:
        first = None
        eeg_shape = (0, len(VEPISET_CH_NAMES), 2000)

    string_dtype = h5py.string_dtype(encoding="utf-8")
    with h5py.File(output_path, "w") as h5:
        h5.attrs["dataset"] = "vepiset"
        h5.attrs["source_root"] = "<local-vepiset-root>"
        h5.attrs["eegcodex_root"] = "<local-eegcodex-root>"
        h5.attrs["created_at_utc"] = run_metadata["created_at_utc"]
        h5.attrs["error_type"] = error_type
        h5.attrs["n_windows"] = len(records)
        h5.attrs["sfreq_hz"] = 500.0
        h5.attrs["metadata_json"] = json.dumps(run_metadata, default=_json_default, sort_keys=True)

        eeg = h5.create_dataset(
            "eeg",
            shape=eeg_shape,
            dtype="float32",
            compression="gzip",
            compression_opts=4,
            chunks=(1, eeg_shape[1], eeg_shape[2]) if eeg_shape[0] else None,
        )

        if first is not None:
            eeg[0] = first
            for row, record in enumerate(records[1:], start=1):
                eeg[row] = _load_raw_window(Path(record.source_path))

        h5.create_dataset("channel_names", data=_string_array(VEPISET_CH_NAMES), dtype=string_dtype)
        h5.create_dataset("rel_path", data=_string_array(r.rel_path for r in records), dtype=string_dtype)
        h5.create_dataset("source_path", data=_string_array(r.rel_path for r in records), dtype=string_dtype)
        h5.create_dataset("split", data=_string_array(r.split for r in records), dtype=string_dtype)
        h5.create_dataset("true_label", data=_string_array(r.true_label for r in records), dtype=string_dtype)
        h5.create_dataset("pred_label", data=_string_array(r.pred_label for r in records), dtype=string_dtype)
        h5.create_dataset("class_name", data=_string_array(r.class_name for r in records), dtype=string_dtype)
        h5.create_dataset("recording_id", data=_string_array(r.recording_id for r in records), dtype=string_dtype)
        h5.create_dataset("global_index", data=np.asarray([r.global_index for r in records], dtype=np.int64))
        h5.create_dataset("split_row", data=np.asarray([r.split_row for r in records], dtype=np.int64))
        h5.create_dataset("class_id", data=np.asarray([r.class_id for r in records], dtype=np.int16))
        h5.create_dataset("start_sample", data=np.asarray([r.start_sample for r in records], dtype=np.int64))
        h5.create_dataset("end_sample", data=np.asarray([r.end_sample for r in records], dtype=np.int64))
        h5.create_dataset("sfreq_hz", data=np.asarray([r.sfreq_hz for r in records], dtype=np.float32))
        h5.create_dataset("prob_spike", data=np.asarray([r.prob_spike for r in records], dtype=np.float32))


def _metrics_for_split(
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_spike: np.ndarray,
    pos_label: Any,
) -> dict[str, Any]:
    labels = list(np.unique(np.concatenate([y_true, y_pred])))
    neg_labels = [label for label in labels if label != pos_label]
    neg_label = neg_labels[0] if neg_labels else None
    metrics: dict[str, Any] = {
        "n_samples": int(y_true.shape[0]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, pos_label=pos_label)),
        "sensitivity": float(recall_score(y_true, y_pred, pos_label=pos_label)),
        "prob_spike_min": float(np.min(prob_spike)) if prob_spike.size else None,
        "prob_spike_max": float(np.max(prob_spike)) if prob_spike.size else None,
    }
    if neg_label is not None:
        metrics["specificity"] = float(recall_score(y_true, y_pred, pos_label=neg_label))
        cm = confusion_matrix(y_true, y_pred, labels=[neg_label, pos_label])
        if cm.shape == (2, 2):
            tn, fp, fn, tp = (int(v) for v in cm.ravel())
            metrics["confusion_matrix"] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    return metrics


def _write_metadata_csv(path: Path, records: list[ErrorRecord]) -> None:
    fieldnames = list(ErrorRecord.__dataclass_fields__.keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(_public_record(record))


def _write_metadata_json(path: Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def _label_counts(values: np.ndarray) -> dict[str, int]:
    labels, counts = np.unique(values, return_counts=True)
    return {str(label): int(count) for label, count in zip(labels, counts)}


def _active_feature_modules(eegcodex_root: Path) -> list[str]:
    feature_dir = eegcodex_root / "src" / "eegcodex" / "features"
    if not feature_dir.is_dir():
        return []
    return sorted(path.name for path in feature_dir.glob("feature_*.py"))


def _resolve_path(path: Path, *, base: Path | None = None) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path.resolve()
    if base is not None:
        return (base / path).resolve()
    return path.resolve()


def _is_incremental_dataset_dir(path: Path) -> bool:
    return path.is_dir() and (path / "index.npz").exists() and (path / "features").is_dir()


def _load_npz_split(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    data = np.load(path, allow_pickle=True)
    if "X" not in data or "y" not in data:
        raise RuntimeError(f"dataset .npz must contain X and y arrays: {path}")
    X = np.asarray(data["X"])
    y = np.asarray(data["y"])
    if X.ndim != 2 or y.shape[0] != X.shape[0]:
        raise RuntimeError(f"Incompatible split shapes in {path}: X={X.shape}, y={y.shape}")
    rel_paths = np.asarray(data["rel_paths"], dtype=object) if "rel_paths" in data else None
    ids = np.asarray(data["ids"]) if "ids" in data else None
    return X, y, rel_paths, ids


def _load_dataset(path: Path, *, split: str) -> tuple[np.ndarray, np.ndarray]:
    if _is_incremental_dataset_dir(path):
        from eegcodex.tabular import load_incremental_dataset

        return load_incremental_dataset(str(path), split=split)
    X, y, _, _ = _load_npz_split(path)
    return X, y


def _split_paths_from_args(args: argparse.Namespace, tabular_dir: Path) -> dict[str, Path]:
    if args.train or args.val or args.test:
        paths: dict[str, Path] = {}
        for split in ("train", "val", "test"):
            explicit = getattr(args, split)
            if explicit is not None:
                paths[split] = _resolve_path(explicit)
            elif _is_incremental_dataset_dir(tabular_dir):
                paths[split] = tabular_dir
            else:
                candidate = tabular_dir / f"{split}.npz"
                if candidate.exists():
                    paths[split] = candidate
        return paths

    if _is_incremental_dataset_dir(tabular_dir):
        return {"train": tabular_dir, "val": tabular_dir, "test": tabular_dir}

    return {split: tabular_dir / f"{split}.npz" for split in ("train", "val", "test")}


def _load_or_build_index(
    *,
    index_path: Path | None,
    tabular_dir: Path,
    out_dir: Path,
    vepiset_root: Path,
    train_frac: float,
    val_frac: float,
    random_state: int,
) -> tuple[dict[str, np.ndarray] | None, str | None]:
    candidates = []
    if index_path is not None:
        candidates.append(index_path)
    candidates.append(tabular_dir / "index.npz")

    for candidate in candidates:
        if candidate.exists():
            return _load_index(candidate), str(candidate)

    reconstructed_dir = out_dir / "reconstructed_index"
    reconstructed_dir.mkdir(parents=True, exist_ok=True)
    print(
        "[xgb-mine] No index.npz found; reconstructing split index from raw VEPiSET "
        f"into {reconstructed_dir}",
        flush=True,
    )
    from eegcodex.tabular import build_feature_index

    built = build_feature_index(
        raw_data_root=str(vepiset_root),
        tabular_dir=str(reconstructed_dir),
        train_frac=train_frac,
        val_frac=val_frac,
        random_state=random_state,
    )
    return _load_index(Path(built)), str(built)


def _rel_paths_for_split(
    *,
    split: str,
    split_path: Path,
    index: dict[str, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if index is not None and f"{split}_idx" in index:
        split_idx = np.asarray(index[f"{split}_idx"], dtype=int)
        rel_paths = np.asarray(index["rel_paths"], dtype=object)[split_idx]
        return rel_paths, split_idx

    if split_path.is_file():
        _, _, rel_paths, ids = _load_npz_split(split_path)
        if rel_paths is not None:
            global_indices = np.asarray(ids, dtype=int) if ids is not None else np.arange(rel_paths.shape[0])
            return np.asarray(rel_paths, dtype=object), global_indices

    raise RuntimeError(
        f"Cannot map {split} rows back to VEPiSET files. Provide --index, use a "
        "tabular directory containing index.npz, or include rel_paths in the split .npz."
    )


def _infer_pos_label(y: np.ndarray, explicit: str | None) -> Any:
    if explicit is not None:
        return explicit
    classes = np.unique(y)
    if "Spike" in classes:
        return "Spike"
    if 1 in classes:
        return 1
    return classes[-1]


def _fit_or_load_xgboost(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    label_encoder: LabelEncoder,
    model_path: Path | None,
    random_state: int,
    n_estimators: int,
    max_depth: int,
    learning_rate: float,
    subsample: float,
    colsample_bytree: float,
) -> XGBClassifier:
    clf = XGBClassifier(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=float(learning_rate),
        subsample=float(subsample),
        colsample_bytree=float(colsample_bytree),
        objective="binary:logistic",
        n_jobs=-1,
        random_state=int(random_state),
        eval_metric="logloss",
        tree_method="hist",
    )
    if model_path is not None:
        clf.load_model(str(model_path))
        return clf

    y_train_encoded = label_encoder.transform(y_train)
    clf.fit(X_train, y_train_encoded)
    return clf


def _predict_xgboost(
    *,
    clf: XGBClassifier,
    X: np.ndarray,
    label_encoder: LabelEncoder,
    pos_label: Any,
    decision_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    classes = list(label_encoder.classes_)
    if len(classes) != 2:
        raise RuntimeError(f"Expected binary labels, got classes={classes!r}")
    if pos_label not in classes:
        raise RuntimeError(f"Positive label {pos_label!r} was not present in training classes {classes!r}")

    proba = clf.predict_proba(X)
    pos_encoded = int(label_encoder.transform([pos_label])[0])
    neg_label = next(label for label in classes if label != pos_label)
    neg_encoded = int(label_encoder.transform([neg_label])[0])

    if proba.ndim != 2 or proba.shape[1] <= pos_encoded:
        raise RuntimeError(f"Unexpected predict_proba shape: {proba.shape}")
    prob_pos = np.asarray(proba[:, pos_encoded], dtype=float)
    pred_encoded = np.where(prob_pos >= float(decision_threshold), pos_encoded, neg_encoded)
    y_pred = label_encoder.inverse_transform(pred_encoded.astype(int))
    return y_pred, prob_pos


def _records_for_split(
    *,
    split: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prob_spike: np.ndarray,
    rel_paths_for_rows: np.ndarray,
    global_indices_for_rows: np.ndarray,
    vepiset_root: Path,
    pos_label: Any,
    hdf5_names: dict[str, str],
    hdf5_row_offsets: dict[str, int],
) -> tuple[list[ErrorRecord], dict[str, list[int]]]:
    fp_rows = np.where((y_true != pos_label) & (y_pred == pos_label))[0].tolist()
    fn_rows = np.where((y_true == pos_label) & (y_pred != pos_label))[0].tolist()
    rows_by_type = {"false_positive": fp_rows, "false_negative": fn_rows}
    records: list[ErrorRecord] = []

    for error_type, split_rows in rows_by_type.items():
        for split_row in split_rows:
            rel_path = str(rel_paths_for_rows[split_row])
            parsed = _parse_vepiset_filename(rel_path)
            hdf5_row = hdf5_row_offsets[error_type]
            hdf5_row_offsets[error_type] += 1
            records.append(
                ErrorRecord(
                    error_type=error_type,
                    split=split,
                    split_row=int(split_row),
                    global_index=int(global_indices_for_rows[split_row]),
                    hdf5_row=hdf5_row,
                    rel_path=rel_path,
                    source_path=str((vepiset_root / rel_path).resolve()),
                    true_label=str(y_true[split_row]),
                    pred_label=str(y_pred[split_row]),
                    prob_spike=float(prob_spike[split_row]),
                    class_id=int(parsed["class_id"]),
                    class_name=str(parsed["class_name"]),
                    recording_id=str(parsed["recording_id"]),
                    start_sample=int(parsed["start_sample"]),
                    end_sample=int(parsed["end_sample"]),
                    sfreq_hz=float(parsed["sfreq_hz"]),
                    hdf5_file=hdf5_names[error_type],
                )
            )

    return records, rows_by_type


def _feature_names(tabular_dir: Path) -> list[str]:
    feat_dir = tabular_dir / "features"
    if not feat_dir.is_dir():
        return []

    ordered_types: list[str] = []
    manifest_paths = [tabular_dir / "features_manifest.json", tabular_dir / "feature_manifest.json"]
    manifest_path = next((path for path in manifest_paths if path.exists()), None)
    if manifest_path is not None:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for entry in manifest.get("features", []):
                if isinstance(entry, dict) and isinstance(entry.get("type_name"), str):
                    ordered_types.append(entry["type_name"])
        except Exception:
            ordered_types = []

    paths = [feat_dir / f"{name}.npz" for name in ordered_types] if ordered_types else sorted(feat_dir.glob("*.npz"))
    names: list[str] = []
    for path in paths:
        if not path.exists():
            continue
        data = np.load(path, allow_pickle=True)
        if "feature_names" in data:
            names.extend(str(name) for name in np.asarray(data["feature_names"], dtype=object))
    return names


def _extra_binary_scores(y_true: np.ndarray, prob_spike: np.ndarray, pos_label: Any) -> dict[str, float | None]:
    y_binary = (y_true == pos_label).astype(int)
    if np.unique(y_binary).size != 2:
        return {"auroc": None, "prauc": None}
    scores: dict[str, float | None] = {"auroc": None, "prauc": None}
    try:
        scores["auroc"] = float(roc_auc_score(y_binary, prob_spike))
    except Exception:
        scores["auroc"] = None
    try:
        scores["prauc"] = float(average_precision_score(y_binary, prob_spike))
    except Exception:
        scores["prauc"] = None
    return scores


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Mine false-positive and false-negative VEPiSET windows from a final "
            "XGBoost model or final eegcodex tabular artifacts."
        )
    )
    parser.add_argument("--eegcodex-root", type=Path, default=DEFAULT_EEGCODEX_ROOT)
    parser.add_argument(
        "--vepiset-root",
        type=Path,
        default=None,
        help="Defaults to <eegcodex-root>/data/vepiset.",
    )
    parser.add_argument(
        "--tabular-dir",
        type=Path,
        default=None,
        help="Defaults to <eegcodex-root>/artifacts/tabular.",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--index", type=Path, default=None, help="Optional index.npz mapping rows to raw rel_paths.")
    parser.add_argument("--train", type=Path, default=None, help="Optional explicit train.npz path.")
    parser.add_argument("--val", type=Path, default=None, help="Optional explicit val.npz path.")
    parser.add_argument("--test", type=Path, default=None, help="Optional explicit test.npz path.")
    parser.add_argument("--model-path", type=Path, default=None, help="Optional saved XGBoost model JSON/UBJ path.")
    parser.add_argument("--positive-label", type=str, default=None)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    parser.add_argument(
        "--mine-splits",
        nargs="+",
        choices=("val", "test", "train"),
        default=("val",),
        help="Splits to mine after fitting/loading the XGBoost model.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    eegcodex_root = _resolve_path(args.eegcodex_root)
    vepiset_arg = args.vepiset_root if args.vepiset_root is not None else Path("data/vepiset")
    tabular_arg = args.tabular_dir if args.tabular_dir is not None else Path("artifacts/tabular")
    vepiset_root = _resolve_path(vepiset_arg, base=eegcodex_root)
    tabular_dir = _resolve_path(tabular_arg, base=eegcodex_root)
    out_dir = _resolve_path(args.out_dir)
    index_path = _resolve_path(args.index) if args.index is not None else None
    model_path = _resolve_path(args.model_path) if args.model_path is not None else None

    if not eegcodex_root.exists():
        raise RuntimeError(f"eegcodex root does not exist: {eegcodex_root}")
    if not vepiset_root.exists():
        raise RuntimeError(f"VEPiSET root does not exist: {vepiset_root}")
    if not tabular_dir.exists():
        raise RuntimeError(f"tabular dir does not exist: {tabular_dir}")
    if model_path is not None and not model_path.exists():
        raise RuntimeError(f"model path does not exist: {model_path}")

    _add_eegcodex_to_path(eegcodex_root)

    import eegcodex
    import sklearn
    import xgboost
    from eegcodex.tabular import VEPISET_CH_NAMES

    split_paths = _split_paths_from_args(args, tabular_dir)
    for split in ("train", *args.mine_splits):
        if split not in split_paths or not split_paths[split].exists():
            raise RuntimeError(f"Missing {split} dataset path: {split_paths.get(split)}")

    index, index_source = _load_or_build_index(
        index_path=index_path,
        tabular_dir=tabular_dir,
        out_dir=out_dir,
        vepiset_root=vepiset_root,
        train_frac=float(args.train_frac),
        val_frac=float(args.val_frac),
        random_state=int(args.random_state),
    )

    X_train, y_train = _load_dataset(split_paths["train"], split="train")
    split_data: dict[str, tuple[np.ndarray, np.ndarray]] = {"train": (X_train, y_train)}
    for split in args.mine_splits:
        split_data[split] = _load_dataset(split_paths[split], split=split)

    pos_label = _infer_pos_label(y_train, args.positive_label)
    label_encoder = LabelEncoder()
    label_encoder.fit(y_train)

    print(
        "[xgb-mine] "
        + (
            f"Loading XGBoost model from {model_path}"
            if model_path is not None
            else f"Training XGBoost on {X_train.shape[0]} windows x {X_train.shape[1]} features"
        ),
        flush=True,
    )
    clf = _fit_or_load_xgboost(
        X_train=X_train,
        y_train=y_train,
        label_encoder=label_encoder,
        model_path=model_path,
        random_state=int(args.random_state),
        n_estimators=int(args.n_estimators),
        max_depth=int(args.max_depth),
        learning_rate=float(args.learning_rate),
        subsample=float(args.subsample),
        colsample_bytree=float(args.colsample_bytree),
    )

    hdf5_names = {
        "false_positive": "false_positives.h5",
        "false_negative": "false_negatives.h5",
    }
    hdf5_row_offsets = {"false_positive": 0, "false_negative": 0}
    records: list[ErrorRecord] = []
    metrics_by_split: dict[str, dict[str, Any]] = {}
    counts_by_split: dict[str, dict[str, int]] = {}

    for split in args.mine_splits:
        X_split, y_split = split_data[split]
        rel_paths_for_rows, global_indices_for_rows = _rel_paths_for_split(
            split=split,
            split_path=split_paths[split],
            index=index,
        )
        if rel_paths_for_rows.shape[0] != X_split.shape[0]:
            raise RuntimeError(
                f"{split} row mapping length does not match X rows: "
                f"{rel_paths_for_rows.shape[0]} vs {X_split.shape[0]}"
            )
        y_pred, prob_spike = _predict_xgboost(
            clf=clf,
            X=X_split,
            label_encoder=label_encoder,
            pos_label=pos_label,
            decision_threshold=float(args.decision_threshold),
        )
        split_records, rows_by_type = _records_for_split(
            split=split,
            y_true=y_split,
            y_pred=y_pred,
            prob_spike=prob_spike,
            rel_paths_for_rows=rel_paths_for_rows,
            global_indices_for_rows=global_indices_for_rows,
            vepiset_root=vepiset_root,
            pos_label=pos_label,
            hdf5_names=hdf5_names,
            hdf5_row_offsets=hdf5_row_offsets,
        )
        records.extend(split_records)

        metrics = _metrics_for_split(
            y_true=y_split,
            y_pred=y_pred,
            prob_spike=prob_spike,
            pos_label=pos_label,
        )
        metrics.update(_extra_binary_scores(y_split, prob_spike, pos_label))
        metrics_by_split[split] = metrics
        counts_by_split[split] = {
            "false_positive": len(rows_by_type["false_positive"]),
            "false_negative": len(rows_by_type["false_negative"]),
        }
        print(
            f"[xgb-mine] {split}: FP={counts_by_split[split]['false_positive']} "
            f"FN={counts_by_split[split]['false_negative']}",
            flush=True,
        )

    fp_records = [record for record in records if record.error_type == "false_positive"]
    fn_records = [record for record in records if record.error_type == "false_negative"]
    feature_modules = _active_feature_modules(eegcodex_root)
    feature_names = _feature_names(tabular_dir)
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    metadata: dict[str, Any] = {
        "created_at_utc": created_at,
        "repo_root": ".",
        "eegcodex_root": "<local-eegcodex-root>",
        "vepiset_root": "<local-vepiset-root>",
        "tabular_dir": _public_path(tabular_dir, label="<local-tabular-dir>"),
        "index_source": _public_path(index_source, label="<local-index-source>"),
        "out_dir": _public_path(out_dir),
        "outputs": {
            "false_positives_h5": _public_path(out_dir / hdf5_names["false_positive"]),
            "false_negatives_h5": _public_path(out_dir / hdf5_names["false_negative"]),
            "errors_metadata_csv": _public_path(out_dir / "errors_metadata.csv"),
            "metadata_json": _public_path(out_dir / "metadata.json"),
        },
        "config": {
            "model": "XGBClassifier",
            "model_path": _public_path(model_path, label="<local-model-path>"),
            "n_estimators": int(args.n_estimators),
            "max_depth": int(args.max_depth),
            "learning_rate": float(args.learning_rate),
            "subsample": float(args.subsample),
            "colsample_bytree": float(args.colsample_bytree),
            "random_state": int(args.random_state),
            "decision_threshold": float(args.decision_threshold),
            "positive_label": str(pos_label),
            "train_frac_for_reconstructed_index": float(args.train_frac),
            "val_frac_for_reconstructed_index": float(args.val_frac),
            "mine_splits": list(args.mine_splits),
            "split_paths": {
                split: _public_path(path, label="<local-split-path>")
                for split, path in split_paths.items()
            },
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "eegcodex": getattr(eegcodex, "__version__", "unknown"),
            "h5py": h5py.__version__,
        },
        "dataset": {
            "channel_names": VEPISET_CH_NAMES,
            "sfreq_hz": 500.0,
            "n_channels": len(VEPISET_CH_NAMES),
            "n_samples_per_window": 2000,
            "split_sizes": {
                split: int(data[0].shape[0])
                for split, data in split_data.items()
            },
            "train_label_counts": _label_counts(y_train),
            "n_tabular_features": int(X_train.shape[1]),
            "feature_names": feature_names,
            "active_feature_module_count": len(feature_modules),
            "active_feature_modules": feature_modules,
        },
        "metrics_by_split": metrics_by_split,
        "error_counts": {
            "total_false_positive": len(fp_records),
            "total_false_negative": len(fn_records),
            "by_split": counts_by_split,
        },
    }

    print(f"[xgb-mine] Writing {len(fp_records)} false positives", flush=True)
    _write_error_hdf5(
        output_path=out_dir / hdf5_names["false_positive"],
        error_type="false_positive",
        records=fp_records,
        run_metadata=metadata,
    )
    print(f"[xgb-mine] Writing {len(fn_records)} false negatives", flush=True)
    _write_error_hdf5(
        output_path=out_dir / hdf5_names["false_negative"],
        error_type="false_negative",
        records=fn_records,
        run_metadata=metadata,
    )
    _write_metadata_csv(out_dir / "errors_metadata.csv", records)
    _write_metadata_json(out_dir / "metadata.json", metadata)

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "error_counts": metadata["error_counts"],
                "metrics_by_split": metrics_by_split,
                "outputs": metadata["outputs"],
            },
            indent=2,
            sort_keys=True,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[xgb-mine] Wrote {out_dir / hdf5_names['false_positive']}", flush=True)
    print(f"[xgb-mine] Wrote {out_dir / hdf5_names['false_negative']}", flush=True)
    print(f"[xgb-mine] Wrote {out_dir / 'errors_metadata.csv'}", flush=True)
    print(f"[xgb-mine] Wrote {out_dir / 'metadata.json'}", flush=True)
    print(f"[xgb-mine] Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
