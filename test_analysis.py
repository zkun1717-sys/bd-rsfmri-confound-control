"""Small synthetic method checks. Run with python -B test_analysis.py."""

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import classification as cv
import inference as inf
import run


class Checks(unittest.TestCase):
    def setUp(self):
        self.cfg = run.settings(True)
        self.data, self.y = run.cohorts(run.synthetic())[0]
        self.plan = cv.make_splits(self.y, 0, self.cfg)

    def test_design(self):
        study = run.settings(False)
        self.assertEqual(study["outer_folds"] * study["repeats"], 250)
        self.assertEqual(study["valid_permutations"], 999)
        self.assertEqual(study["feature_shuffles"], 20)
        for i, (x, y) in enumerate(run.cohorts(run.synthetic())):
            self.assertEqual(x.shape, ((101, 96)[i], 235))
            a = cv.make_splits(y, i, study)
            b = cv.make_splits(y, i, study)
            self.assertFalse(inf.invalid_mapping(y, a))
            for first, second in zip(a, b):
                visits = np.zeros(len(y), dtype=int)
                for (tr, te, inner), (tr2, te2, other) in zip(first, second):
                    np.testing.assert_array_equal(tr, tr2)
                    np.testing.assert_array_equal(te, te2)
                    self.assertFalse(np.intersect1d(tr, te).size)
                    visits[te] += 1
                    for (u, v), (u2, v2) in zip(inner, other):
                        np.testing.assert_array_equal(u, u2)
                        np.testing.assert_array_equal(v, v2)
                        self.assertFalse(np.intersect1d(tr[u], tr[v]).size)
                        self.assertFalse(np.intersect1d(tr[v], te).size)
                self.assertTrue(np.all(visits == 1))
        self.assertEqual(cv.inner_seed(20260912, 1, 2, 3), 20260912 + 100000 + 204)
        self.assertEqual(inf.task_seed(2, 3), 20260916 + 2300)

    def test_nested_training_scope(self):
        train, test, inner = self.plan[0][0]
        expected = [train[a] for a, _ in inner] * 5 + [train]
        fitted, scaled = [], []
        reg = cv.ResidualizeImagingOnCovariates
        fit_reg, fit_scale = reg.fit, StandardScaler.fit

        def record_reg(obj, x, *args, **kwargs):
            fitted.append(x.copy())
            return fit_reg(obj, x, *args, **kwargs)

        def record_scale(obj, x, *args, **kwargs):
            scaled.append(x.copy())
            return fit_scale(obj, x, *args, **kwargs)

        with patch.object(reg, "fit", record_reg), patch.object(StandardScaler, "fit", record_scale):
            cv.fit_fold(self.data, self.y, train, test, inner, "M1", self.cfg)
        self.assertEqual((len(fitted), len(scaled)), (len(expected), len(expected)))
        for rows, raw, residual in zip(expected, fitted, scaled):
            np.testing.assert_array_equal(raw, self.data[rows])
            z = np.column_stack((np.ones(len(raw)), raw[:, :3]))
            beta = np.linalg.lstsq(z, raw[:, 3:], rcond=None)[0]
            np.testing.assert_allclose(residual, raw[:, 3:] - z @ beta, atol=1e-10)

    def test_pairing_and_shuffles(self):
        rows, state = cv.evaluate(self.data, self.y, self.plan, self.cfg, save_for_roi=True)
        estimates, pairs, delta = cv.summary(rows[::-1])
        self.assertEqual(len(estimates), 4)
        self.assertEqual(len(state), 12)
        diffs = cv.series(rows, "M2") - cv.series(rows, "M0")
        np.testing.assert_allclose([v["M2_minus_M0"] for v in pairs], diffs)
        self.assertAlmostEqual(delta["sd"], np.std(diffs, ddof=1))
        self.assertTrue(inf.invalid_mapping(np.zeros_like(self.y), self.plan))
        self.assertEqual(inf.p_value([0.25, 0.5, 0.75], 0.5), (2, 0.75))
        with patch.object(inf, "evaluate", wraps=cv.evaluate) as observed:
            null, tests = inf.joint_permutation(self.data, self.y, self.plan, self.cfg, rows)
        rng = np.random.RandomState(self.cfg["label_seed"])
        self.assertEqual(len(observed.call_args_list), len(null))
        for (args, kwargs), item in zip(observed.call_args_list, null):
            labels = rng.permutation(self.y)
            while inf.invalid_mapping(labels, self.plan):
                labels = rng.permutation(self.y)
            np.testing.assert_array_equal(args[1], labels)
            self.assertIs(args[2], self.plan)
            self.assertEqual(kwargs["models"], ("M1", "M3"))
            self.assertEqual(item["maximum"], max(item["M1"], item["M3"]))
        for row in tests:
            count = sum(v[row["statistic"]] >= row["observed"] for v in null)
            self.assertAlmostEqual(row["p_value"], (count + 1) / (len(null) + 1))

    def test_ties(self):
        a = np.ones((4, 232))
        b = np.zeros_like(a)
        a[0, 0] = -1
        b[0, 1] = 1
        ranks, stats = inf.rankings(a, b)
        self.assertEqual(ranks[0]["M1_rank"], 116)
        self.assertEqual(ranks[1]["M3_rank"], 1)
        self.assertEqual(ranks[116]["M1_rank"], 1)
        self.assertEqual(stats[1]["overlap"], 12)
        self.assertAlmostEqual(stats[1]["spearman"], 1.0)
        self.assertEqual(stats[0]["jaccard"], 11 / 13)
        for m in ("M1", "M3"):
            for start in (0, 116):
                self.assertEqual(sorted(r[m + "_rank"] for r in ranks[start:start + 116]),
                                 list(range(1, 117)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        unittest.main()
