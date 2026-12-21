"""Local CLI for the candidate classification analysis."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from classification import MODELS, evaluate, make_splits, require, summary
from inference import invalid_mapping, joint_permutation, roi_analysis

FEATURES = ["{}_{:03d}".format(modality, i) for modality in ("zfALFF", "zKccReHo")
            for i in range(1, 117)]
COLUMNS = ["bd", "in_sensitivity", "age_years", "male", "mean_power_fd_mm"] + FEATURES


def settings(demo):
    cfg = json.loads(Path(__file__).with_name("parameters.json").read_text(encoding="utf-8"))
    fixed = dict(random_seed=20260912, outer_folds=5, repeats=50, inner_folds=5,
                 label_seed=20260915, valid_permutations=999, importance_seed=20260916,
                 feature_shuffles=20, top_per_modality=12)
    require(all(type(cfg.get(k)) is int and cfg[k] == v for k, v in fixed.items()),
            "Unexpected study design")
    controls = cfg["estimator_controls"]
    require(controls == {"logistic_max_iter": 5000, "logistic_tol": 0.0001,
                         "svm_cache_size_mb": 512}, "Unexpected fit settings")
    models = cfg["models"]
    require(set(models) == set(MODELS), "Unknown model")
    for m in MODELS[:3]:
        require(models[m] == {"solver": "liblinear", "C": [0.001, 0.01, 0.1, 1, 10]},
                "Unexpected logistic grid")
    require(models["M3"] == {"C": [0.1, 1, 10], "gamma": ["scale", 0.001, 0.01]},
            "Unexpected SVM grid")
    if demo:
        cfg.update(outer_folds=3, repeats=2, inner_folds=2,
                   valid_permutations=2, feature_shuffles=2)
    return cfg


def synthetic():
    """Independent artificial rows with a fixed study-sized design."""
    rng = np.random.RandomState(41)
    y = rng.permutation(np.repeat([0, 1], [45, 56]))
    subset = np.zeros(len(y), dtype=int)
    for label, count in ((0, 43), (1, 53)):
        subset[rng.choice(np.flatnonzero(y == label), count, replace=False)] = 1
    age = rng.uniform(20, 70, len(y))
    male = rng.randint(2, size=len(y))
    fd = rng.uniform(0.01, 0.19, size=len(y))
    images = rng.normal(size=(len(y), len(FEATURES)))
    images += (age[:, None] - 40) / 80 + fd[:, None] + 0.1 * male[:, None]
    images[:, :4] += 0.35 * y[:, None]
    return np.column_stack((y, subset, age, male, fd, images))


def read_input(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        require(next(reader, []) == COLUMNS, "Incorrect column names or order")
        rows = []
        for row in reader:
            require(len(rows) < 101 and len(row) == len(COLUMNS), "Unexpected input shape")
            rows.append([float(v) for v in row])
    return np.asarray(rows, dtype=np.float64)


def cohorts(matrix):
    require(matrix.shape == (101, len(COLUMNS)) and np.isfinite(matrix).all(),
            "Expected a finite primary matrix")
    require(np.isin(matrix[:, [0, 1, 3]], [0, 1]).all(), "Binary codes must be 0 or 1")
    require((matrix[:, 2] > 0).all() and ((matrix[:, 4] >= 0) & (matrix[:, 4] <= 0.20)).all(),
            "Invalid age or mean Power FD")
    y = matrix[:, 0].astype(np.int64)
    subset = matrix[:, 1].astype(bool)
    features = matrix[:, 5:].astype(np.float32)
    require(np.isfinite(features).all(), "Invalid feature precision")
    data = np.column_stack((matrix[:, 2:5], features.astype(np.float64)))
    require(np.bincount(y, minlength=2).tolist() == [45, 56], "Incorrect primary groups")
    require(np.bincount(y[subset], minlength=2).tolist() == [43, 53],
            "Incorrect sensitivity groups")
    return (data, y), (data[subset], y[subset])


def analyze(matrix, cfg):
    primary, sensitivity = cohorts(matrix)
    tables = {"repeats": [], "performance": [], "paired": [], "paired_summary": []}
    means = []
    for index, (data, y) in enumerate((primary, sensitivity)):
        name = ("primary", "sensitivity")[index]
        plan = make_splits(y, index, cfg)
        require(not invalid_mapping(y, plan), "A training or evaluation fold lacks a class")
        rows, state = evaluate(data, y, plan, cfg, save_for_roi=index == 0)
        estimates, pairs, delta = summary(rows)
        for table, values in (("repeats", rows), ("performance", estimates),
                              ("paired", pairs), ("paired_summary", [delta])):
            tables[table].extend(dict(cohort=name, **r) for r in values)
        means.append({r["model"]: r["auc_mean"] for r in estimates})
        if index == 0:
            main_plan, main_rows, main_state = plan, rows, state
    tables["auc_difference"] = [{"model": m, "sensitivity_minus_primary": means[1][m] - means[0][m]}
                                for m in MODELS]
    data, y = primary
    tables["null"], tables["tests"] = joint_permutation(data, y, main_plan, cfg, main_rows)
    tables["ranks"], tables["concordance"] = roi_analysis(data, y, main_plan, main_state, cfg)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "study"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    demo = args.mode == "demo"
    if demo != (args.input is None):
        parser.error("Use --input for study only")
    cfg = settings(demo)
    args.output.mkdir(exist_ok=False)
    with threadpool_limits(limits=1):
        tables = analyze(synthetic() if demo else read_input(args.input), cfg)
    for name, rows in tables.items():
        filename = args.mode + "_" + name + ".csv"
        with (args.output / filename).open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print("Completed " + args.mode + " analysis. Aggregate tables written.")


if __name__ == "__main__":
    try:
        main()
    except FileExistsError:
        sys.exit("Choose an unused output directory.")
    except Exception:
        sys.exit("Analysis stopped. Check dependencies, input schema and output access.")
