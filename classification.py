"""Fold-local models and repeated nested cross-validation."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = ("M0", "M1", "M2", "M3")
IMAGING = ("M1", "M3")
METRICS = ("auc", "balanced_accuracy", "sensitivity", "specificity", "f1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


class SelectCovariates(BaseEstimator, TransformerMixin):
    def __init__(self, n_covariates=3):
        self.n_covariates = n_covariates
    def fit(self, data, y=None):
        data = np.asarray(data)
        if data.ndim != 2 or data.shape[1] <= self.n_covariates:
            raise ValueError("Invalid model input")
        self.n_features_in_ = int(data.shape[1])
        return self
    def transform(self, data):
        data = np.asarray(data)
        if data.ndim != 2 or data.shape[1] != self.n_features_in_:
            raise ValueError("Invalid model input")
        return np.asarray(data[:, :self.n_covariates], dtype=np.float64)


class ResidualizeImagingOnCovariates(BaseEstimator, TransformerMixin):
    def __init__(self, n_covariates=3, output_mode="residual_only"):
        self.n_covariates = n_covariates
        self.output_mode = output_mode
    def fit(self, data, y=None):
        data = np.asarray(data, dtype=np.float64)
        if self.output_mode not in ("residual_only", "covariates_plus_residual"):
            raise ValueError("Invalid model input")
        if data.ndim != 2 or data.shape[1] <= self.n_covariates:
            raise ValueError("Invalid model input")
        if not np.isfinite(data).all():
            raise ValueError("Invalid model input")
        z = data[:, :self.n_covariates]
        x = data[:, self.n_covariates:]
        design = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
        self.coef_ = np.linalg.lstsq(design, x, rcond=None)[0]
        self.n_features_in_ = int(data.shape[1])
        self.n_imaging_features_ = int(x.shape[1])
        self.n_training_samples_ = int(data.shape[0])
        return self
    def transform(self, data):
        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != self.n_features_in_:
            raise ValueError("Invalid model input")
        if not np.isfinite(data).all():
            raise ValueError("Invalid model input")
        z = data[:, :self.n_covariates]
        x = data[:, self.n_covariates:]
        design = np.column_stack([np.ones(z.shape[0], dtype=np.float64), z])
        residual = x - np.dot(design, self.coef_)
        if self.output_mode == "residual_only":
            return residual
        return np.column_stack([z, residual])


def inner_seed(base_seed, cohort_index, repeat_index, outer_fold):
    return int(base_seed + 100000 * cohort_index + 100 * repeat_index + outer_fold + 1)


def make_estimator(model_name, config):
    common_lr = dict(
        penalty="l2", solver=config["models"][model_name].get("solver", "liblinear"),
        class_weight="balanced", max_iter=int(config["estimator_controls"]["logistic_max_iter"]),
        tol=float(config["estimator_controls"]["logistic_tol"]),
        random_state=int(config["random_seed"]),
    )
    if model_name == "M0":
        pipeline = Pipeline([
            ("select_z", SelectCovariates(n_covariates=3)),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(**common_lr)),
        ])
        grid = {"clf__C": config["models"]["M0"]["C"]}
    elif model_name == "M1":
        pipeline = Pipeline([
            ("residualize", ResidualizeImagingOnCovariates(3, "residual_only")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(**common_lr)),
        ])
        grid = {"clf__C": config["models"]["M1"]["C"]}
    elif model_name == "M2":
        pipeline = Pipeline([
            ("residualize", ResidualizeImagingOnCovariates(3, "covariates_plus_residual")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(**common_lr)),
        ])
        grid = {"clf__C": config["models"]["M2"]["C"]}
    elif model_name == "M3":
        pipeline = Pipeline([
            ("residualize", ResidualizeImagingOnCovariates(3, "residual_only")),
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", class_weight="balanced", probability=False,
                        cache_size=float(config["estimator_controls"]["svm_cache_size_mb"]),
                        random_state=int(config["random_seed"]))),
        ])
        grid = {"clf__C": config["models"]["M3"]["C"],
                "clf__gamma": config["models"]["M3"]["gamma"]}
    else:
        raise ValueError("Invalid model input")
    clone(pipeline)
    return pipeline, grid


def calculate_metrics(y, score, predicted):
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    sensitivity = float(tp) / float(tp + fn) if (tp + fn) else float("nan")
    specificity = float(tn) / float(tn + fp) if (tn + fp) else float("nan")
    return {
        "auc": float(roc_auc_score(y, score)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "sensitivity": sensitivity, "specificity": specificity,
        "f1": float(f1_score(y, predicted, pos_label=1, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def validate_partition(train, test, n):
    require(len(train) and len(test) and np.array_equal(
        np.sort(np.concatenate([train, test])), np.arange(n)),
        "Partition has overlapping, missing or invalid rows")


def make_splits(y, cohort_index, cfg):
    """Inner indices are relative to the sorted outer training rows."""
    k = cfg["outer_folds"]
    seed = cfg["random_seed"]
    splitter = RepeatedStratifiedKFold(
        n_splits=k, n_repeats=cfg["repeats"], random_state=seed)
    plan = [[] for _ in range(cfg["repeats"])]
    for step, (train, test) in enumerate(splitter.split(np.zeros(len(y)), y)):
        repeat, fold = divmod(step, k)
        train, test = np.sort(train), np.sort(test)
        validate_partition(train, test, len(y))
        inner = StratifiedKFold(n_splits=cfg["inner_folds"], shuffle=True,
                                random_state=inner_seed(seed, cohort_index, repeat, fold))
        cv = []
        seen = np.zeros(len(train), dtype=int)
        for a, b in inner.split(np.zeros(len(train)), y[train]):
            validate_partition(a, b, len(train))
            seen[b] += 1
            cv.append((np.sort(a), np.sort(b)))
        require(np.all(seen == 1), "Incomplete inner validation coverage")
        plan[repeat].append((train, test, cv))
    for folds in plan:
        tests = np.concatenate([s[1] for s in folds])
        require(len(folds) == k and np.array_equal(np.sort(tests), np.arange(len(y))),
                "Invalid outer test coverage")
    return plan


def bd_score(pipeline, model, data):
    classes = list(pipeline.named_steps["clf"].classes_)
    require(classes == [0, 1], "Unexpected class orientation")
    if model == "M3":
        return np.asarray(pipeline.decision_function(data), dtype=float)
    return np.asarray(pipeline.predict_proba(data)[:, classes.index(1)], dtype=float)


def fit_fold(data, y, train, test, cv, model, cfg):
    pipeline, grid = make_estimator(model, cfg)
    search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=cv, refit=True,
                          n_jobs=1, error_score="raise", return_train_score=False)
    search.fit(data[train], y[train])
    require(np.isfinite(search.best_score_), "Non-finite inner AUC")
    score = bd_score(search.best_estimator_, model, data[test])
    require(np.isfinite(score).all(), "Non-finite test scores")
    return score, dict(search.best_params_)


def evaluate(data, y, plan, cfg, models=MODELS, save_for_roi=False):
    """Keep only the selected fold parameters and scores needed for refit checks."""
    rows, state = [], {}
    for repeat, folds in enumerate(plan):
        scores = {m: np.full(len(y), np.nan) for m in models}
        seen = {m: np.zeros(len(y), dtype=int) for m in models}
        for fold, (train, test, cv) in enumerate(folds):
            for model in models:
                score, params = fit_fold(data, y, train, test, cv, model, cfg)
                scores[model][test] = score
                seen[model][test] += 1
                if save_for_roi and model in IMAGING:
                    state[repeat, fold, model] = (params, score.copy(), test.copy())
        for model in models:
            s = scores[model]
            require(np.all(seen[model] == 1) and np.isfinite(s).all(),
                    "Every row needs exactly one test score per repeat")
            pred = (s >= (0.0 if model == "M3" else 0.5)).astype(np.int64)
            metrics = calculate_metrics(y, s, pred)
            row = {"repeat": repeat, "model": model}
            row.update({key: float(metrics[key]) for key in METRICS})
            rows.append(row)
    return rows, state


def series(rows, model, key="auc"):
    selected = sorted((r for r in rows if r["model"] == model), key=lambda r: r["repeat"])
    require(len(selected) >= 2 and [r["repeat"] for r in selected] == list(range(len(selected))),
            "Incomplete or duplicate repeats")
    return np.asarray([r[key] for r in selected], dtype=float)


def summary(rows):
    result = []
    for model in MODELS:
        item = {"model": model}
        for key in METRICS:
            v = series(rows, model, key)
            item[key + "_mean"] = float(v.mean())
            item[key + "_sd"] = float(v.std(ddof=1))
        result.append(item)
    base, augmented = series(rows, "M0"), series(rows, "M2")
    require(base.shape == augmented.shape, "Unpaired repeats")
    diffs = augmented - base
    pairs = [{"repeat": i, "M0_auc": a, "M2_auc": b, "M2_minus_M0": b - a}
             for i, (a, b) in enumerate(zip(base, augmented))]
    delta = {"mean": float(diffs.mean()), "sd": float(diffs.std(ddof=1))}
    return result, pairs, delta
