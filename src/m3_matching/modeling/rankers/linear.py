"""Hai mô hình xếp hạng tuyến tính, điểm = ``w·x``: Pairwise Logistic và Conditional Logit.

Cả hai điền NaN bằng median học trên Train và nhận trọng số theo entry (chính sách B/C/D).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from src.m3_matching.modeling.matching_model import MatchingModel
from src.m3_matching.modeling.matching_model.reference import _NanMedianImputer
from src.m3_matching.modeling.rankers.groups import (
    group_offsets,
    group_spans,
    linear_importance,
)


class _LinearRanker(MatchingModel):
    coef_: NDArray[np.float64]

    def _score(self, X):
        return self.imputer_.transform(X) @ self.coef_

    def feature_importance(self) -> dict[str, float] | None:
        return linear_importance(self.feature_names, getattr(self, "coef_", None))


class PairwiseLogisticModel(_LinearRanker):
    """RankNet tuyến tính: học ``w·(x_đúng − x_sai) > 0`` trong cùng một entry.

    Mỗi entry lấy tối đa ``max_negatives`` ứng viên sai (ngẫu nhiên theo ``seed``); mỗi cặp hiệu mang
    trọng số của entry.
    """

    def __init__(self, *, C: float = 1.0, max_negatives: int = 20, seed: int = 0) -> None:
        self.C = C
        self.max_negatives = max_negatives
        self.seed = seed

    def _pair_differences(self, Xt, y, groups, sample_weight) -> tuple[NDArray, NDArray]:
        rng = np.random.default_rng(self.seed)
        diffs, weights = [], []
        for a, b in group_spans(groups):
            pos = np.flatnonzero(y[a:b] > 0.5)
            neg = np.flatnonzero(y[a:b] <= 0.5)
            if pos.size != 1 or neg.size == 0:
                continue
            if neg.size > self.max_negatives:
                neg = rng.choice(neg, self.max_negatives, replace=False)
            diffs.append(Xt[a + pos[0]] - Xt[a + neg])
            weights.append(np.full(neg.size, 1.0 if sample_weight is None else float(sample_weight[a + pos[0]])))
        if not diffs:
            raise ValueError("không có entry nào vừa có đáp án vừa có ứng viên sai")
        return np.vstack(diffs), np.concatenate(weights)

    def _fit(self, X, y, groups, sample_weight) -> None:
        self.imputer_ = _NanMedianImputer().fit(X)
        D, W = self._pair_differences(self.imputer_.transform(X), y, groups, sample_weight)
        # Hai chiều (d, 1) và (−d, 0): bài toán đối xứng nên không cần hệ số chặn.
        est = LogisticRegression(C=self.C, fit_intercept=False, max_iter=2000)
        est.fit(np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))], sample_weight=np.r_[W, W])
        self.coef_ = est.coef_.ravel()


class ConditionalLogitModel(_LinearRanker):
    """``P(ứng viên i là đáp án) = softmax_i(w·x_i)`` trên pool của entry.

    Cực đại log-likelihood có trọng số theo entry, phạt L2 ``l2/2·||w||²``, tối ưu bằng L-BFGS.
    """

    def __init__(self, *, l2: float = 1e-3) -> None:
        self.l2 = l2

    @staticmethod
    def _positive_index(y, groups) -> NDArray[np.intp]:
        """Vị trí đáp án của từng entry; -1 nếu entry không có đúng một đáp án."""
        pos_idx = np.full(len(groups), -1)
        for g, (a, b) in enumerate(group_spans(groups)):
            p = np.flatnonzero(y[a:b] > 0.5)
            if p.size == 1:
                pos_idx[g] = a + p[0]
        return pos_idx

    def _fit(self, X, y, groups, sample_weight) -> None:
        self.imputer_ = _NanMedianImputer().fit(X)
        Xt = self.imputer_.transform(X)
        starts = group_offsets(groups)[:-1]
        pos_idx = self._positive_index(y, groups)
        keep = pos_idx >= 0
        if not keep.any():
            raise ValueError("không có entry nào có đáp án")
        gw = np.ones(len(groups)) if sample_weight is None else sample_weight[starts].astype(float)
        gw = np.where(keep, gw, 0.0)
        gw = gw / gw.sum()
        group_of = np.repeat(np.arange(len(groups)), groups)
        x_pos = Xt[np.where(keep, pos_idx, 0)]

        def loss_grad(w: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
            s = Xt @ w
            m = np.maximum.reduceat(s, starts)
            e = np.exp(s - m[group_of])
            z = np.add.reduceat(e, starts)
            p = e / z[group_of]
            loss = float(np.sum(gw * (m + np.log(z) - x_pos @ w))) + 0.5 * self.l2 * float(w @ w)
            expected_x = np.add.reduceat(p[:, None] * Xt, starts)  # E[x] theo softmax của từng entry
            grad = ((expected_x - x_pos) * gw[:, None]).sum(axis=0) + self.l2 * w
            return loss, grad

        res = minimize(loss_grad, np.zeros(Xt.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.coef_ = res.x
