"""Joint label permutations and separate, descriptive feature rankings."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from classification import IMAGING, bd_score, evaluate, make_estimator, require, series

N_PER_METRIC = 116
N_FEATURES = 2 * N_PER_METRIC
TOP_N_PER_METRIC = 12
IMPORTANCE_SEED = 20260916
REFIT_TOL = 1e-12
SIGN_TOL = 1e-15


def class_counts(labels, index):
    return np.bincount(labels[index], minlength=2).astype(int).tolist()


def invalid_mapping(labels, splits):
    for repeat_index, repeat_splits in enumerate(splits):
        for outer_fold, (train_index, test_index, inner_cv) in enumerate(repeat_splits):
            for partition, index in (("outer_train", train_index), ("outer_test", test_index)):
                counts = class_counts(labels, index)
                if min(counts) == 0:
                    return True
            inner_positions = labels[train_index]
            for inner_fold, (inner_train, inner_validation) in enumerate(inner_cv):
                for partition, positions in (("inner_train", inner_train),
                                             ("inner_validation", inner_validation)):
                    counts = class_counts(inner_positions, positions)
                    if min(counts) == 0:
                        return True
    return False


def p_value(null, observed):
    null = np.asarray(null, dtype=float)
    require(null.ndim == 1 and len(null) and np.isfinite(null).all()
            and np.isfinite(observed), "Missing test statistics")
    count = int(np.sum(null >= observed))
    return count, (count + 1.0) / (len(null) + 1.0)


def joint_permutation(data, y, plan, cfg, observed_rows):
    """A single shuffled label vector drives both searches and all repeats."""
    rng = np.random.RandomState(cfg["label_seed"])
    observed = {m: float(series(observed_rows, m).mean()) for m in IMAGING}
    observed["maximum"] = max(observed.values())
    null = []
    attempts = 0
    while len(null) < cfg["valid_permutations"]:
        attempts += 1
        labels = rng.permutation(y).astype(np.int64)
        if invalid_mapping(labels, plan):
            continue
        rows, _ = evaluate(data, labels, plan, cfg, models=IMAGING)
        means = {m: float(series(rows, m).mean()) for m in IMAGING}
        null.append({"permutation": len(null) + 1, "attempt": attempts,
                     "maximum": max(means.values()), **means})
    tests = []
    for key in ("maximum", "M1", "M3"):
        values = [entry[key] for entry in null]
        exceed, p = p_value(values, observed[key])
        tests.append({"statistic": key, "observed": observed[key],
                      "null_mean": float(np.mean(values)), "exceedances": exceed,
                      "valid": len(null), "rejected": attempts - len(null), "p_value": p})
    return null, tests


def task_seed(repeat_index, outer_fold):
    return int(IMPORTANCE_SEED + repeat_index * 1000 + outer_fold * 100)


def top_within_metric(values):
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros(N_FEATURES, dtype=np.int64)
    for start in (0, N_PER_METRIC):
        local = values[start:start + N_PER_METRIC]
        order = np.lexsort((np.arange(N_PER_METRIC), -local))
        result[start + order[:TOP_N_PER_METRIC]] = 1
    return result


def rank_table(frame, primary_key, secondary_columns):
    columns = [primary_key] + list(secondary_columns) + ["feature_index_zero_based"]
    ascending = [False] * (1 + len(secondary_columns)) + [True]
    ranked = frame.sort_values(columns, ascending=ascending).reset_index(drop=True)
    ranked["rank_within_metric"] = np.arange(1, len(ranked) + 1)
    return ranked


def roi_fold(data, y, train, test, repeat, fold, state, cfg):
    """Use only observed-label parameters chosen on this outer training fold."""
    results = {}
    for model in IMAGING:
        params, saved, saved_test = state[repeat, fold, model]
        require(np.array_equal(test, saved_test), "Different held-out rows")
        estimator, grid = make_estimator(model, cfg)
        require(set(params) == set(grid) and all(params[k] in grid[k] for k in grid),
                "Unexpected selected parameters")
        estimator.set_params(**params)
        estimator.fit(data[train], y[train])
        score = bd_score(estimator, model, data[test])
        require(score.shape == saved.shape and np.max(np.abs(score - saved)) <= REFIT_TOL,
                "Refit does not reproduce held-out scores")
        clf = estimator.named_steps["clf"]
        if model == "M1":
            results[model] = np.asarray(clf.coef_[0], dtype=np.float64).copy()
            continue
        baseline_auc = roc_auc_score(y[test], score)
        transformed = estimator.named_steps["residualize"].transform(data[test])
        transformed = estimator.named_steps["scale"].transform(transformed)
        direct = np.asarray(clf.decision_function(transformed), dtype=float)
        require(np.max(np.abs(direct - score)) <= REFIT_TOL, "Transform mismatch")
        rng = np.random.RandomState(task_seed(repeat, fold))
        drops = np.empty((N_FEATURES, cfg["feature_shuffles"]), dtype=np.float64)
        for j in range(N_FEATURES):
            for draw in range(cfg["feature_shuffles"]):
                permuted = transformed.copy()
                order = rng.permutation(len(test))
                permuted[:, j] = transformed[order, j]
                shuffled = np.asarray(clf.decision_function(permuted), dtype=float)
                drops[j, draw] = baseline_auc - roc_auc_score(y[test], shuffled)
        require(np.isfinite(drops).all(), "Non-finite importance")
        results[model] = np.mean(drops, axis=1)
    return results["M1"], results["M3"]


def rankings(coefficients, drops):
    betas, losses = map(lambda a: np.asarray(a, dtype=np.float64), (coefficients, drops))
    require(betas.ndim == 2 and betas.shape == losses.shape and len(betas) > 0
            and betas.shape[1] == N_FEATURES and np.isfinite(betas).all()
            and np.isfinite(losses).all(), "Invalid fold statistics")
    positive = np.sum(betas > SIGN_TOL, axis=0)
    negative = np.sum(betas < -SIGN_TOL, axis=0)
    frame = pd.DataFrame({
        "feature_index_zero_based": np.arange(N_FEATURES),
        "roi_position": np.tile(np.arange(1, N_PER_METRIC + 1), 2),
        "modality": np.repeat(["zfALFF", "zKccReHo"], N_PER_METRIC),
        "M1_median_absolute_beta": np.median(np.abs(betas), axis=0),
        "M1_sign_consistency": np.maximum(positive, negative) / float(len(betas)),
        "M1_top_frequency": np.mean([top_within_metric(np.abs(x)) for x in betas], axis=0),
        "M3_median_auc_drop": np.median(losses, axis=0),
        "M3_positive_fraction": np.mean(losses > 0, axis=0),
        "M3_top_frequency": np.mean([top_within_metric(x) for x in losses], axis=0)
    })
    tables, concordance = [], []
    for modality in ("zfALFF", "zKccReHo"):
        group = frame.loc[frame["modality"] == modality].copy()
        for model, primary, secondary in (
                ("M1", "M1_median_absolute_beta", "M1_sign_consistency"),
                ("M3", "M3_median_auc_drop", "M3_positive_fraction")):
            ordered = rank_table(group.copy(), primary, [secondary, model + "_top_frequency"])
            ranks = ordered.set_index("feature_index_zero_based")["rank_within_metric"]
            group[model + "_rank"] = group["feature_index_zero_based"].map(ranks)
            require(sorted(ranks) == list(range(1, N_PER_METRIC + 1)), "Invalid ranks")
        a = group["M1_rank"].to_numpy()
        b = group["M3_rank"].to_numpy()
        top_a, top_b = a <= TOP_N_PER_METRIC, b <= TOP_N_PER_METRIC
        overlap = int(np.sum(top_a & top_b))
        union = int(np.sum(top_a | top_b))
        concordance.append({"modality": modality, "spearman": float(np.corrcoef(a, b)[0, 1]),
                            "top_n": TOP_N_PER_METRIC, "overlap": overlap,
                            "union": union, "jaccard": overlap / float(union)})
        tables.append(group)
    return pd.concat(tables, ignore_index=True).to_dict("records"), concordance


def roi_analysis(data, y, plan, state, cfg):
    require(cfg["importance_seed"] == IMPORTANCE_SEED
            and cfg["top_per_modality"] == TOP_N_PER_METRIC, "Incompatible ROI settings")
    results = [roi_fold(data, y, train, test, repeat, fold, state, cfg)
               for repeat, folds in enumerate(plan)
               for fold, (train, test, _) in enumerate(folds)]
    return rankings(*zip(*results))
