"""Юнит-тесты метрик.

Главный тест — test_point_adjust_inflates_random_score — воспроизводит результат
Kim et al. (AAAI 2022): под протоколом point-adjust случайный скор выглядит почти
идеальным. Если он падает, реализация метрик неверна и всем числам в работе
доверять нельзя.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import (  # noqa: E402
    evaluate, event_metrics, point_adjust, point_wise_prf,
    range_based_prf, ranges, threshold_free,
)


# ---------------------------------------------------------------- ranges
def test_ranges_basic():
    assert ranges([0, 1, 1, 0, 0, 1, 0]) == [(1, 2), (5, 5)]
    assert ranges([1, 1, 1]) == [(0, 2)]
    assert ranges([0, 0]) == []
    assert ranges([]) == []


def test_ranges_touching_edges():
    assert ranges([1, 0, 1]) == [(0, 0), (2, 2)]


# ---------------------------------------------------------------- поточечные
def test_perfect_and_inverted_detector():
    y = np.array([0, 0, 1, 1, 0, 0])
    assert point_wise_prf(y, y) == (1.0, 1.0, 1.0)
    inverted = 1 - y
    prec, rec, f1 = point_wise_prf(inverted, y)
    assert (prec, rec, f1) == (0.0, 0.0, 0.0)


def test_threshold_free_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.9, 0.95])
    m = threshold_free(score, y)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)


def test_threshold_free_degenerate_labels_is_nan():
    y = np.zeros(10, dtype=int)
    m = threshold_free(np.random.rand(10), y)
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])


# ---------------------------------------------------------------- range-based
def test_range_based_perfect():
    y = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0])
    p, r, f = range_based_prf(y, y)
    assert (p, r, f) == pytest.approx((1.0, 1.0, 1.0))


def test_range_based_half_overlap():
    """Предсказана ровно половина одного аномального отрезка."""
    y = np.array([0, 1, 1, 1, 1, 0])
    pred = np.array([0, 1, 1, 0, 0, 0])
    p, r, _ = range_based_prf(pred, y, alpha=0.0)
    assert r == pytest.approx(0.5)   # покрыта половина истинного отрезка
    assert p == pytest.approx(1.0)   # всё предсказанное попало внутрь аномалии


def test_range_based_existence_reward():
    """alpha=1 даёт полный recall за единственное попадание в отрезок."""
    y = np.array([0, 1, 1, 1, 1, 0])
    pred = np.array([0, 1, 0, 0, 0, 0])
    _, r, _ = range_based_prf(pred, y, alpha=1.0)
    assert r == pytest.approx(1.0)
    _, r0, _ = range_based_prf(pred, y, alpha=0.0)
    assert r0 == pytest.approx(0.25)


def test_range_based_fragmentation_penalty():
    """Разорванное предсказание одного события штрафуется множителем 1/n."""
    y = np.array([0, 1, 1, 1, 1, 0])
    whole = np.array([0, 1, 1, 1, 1, 0])
    split = np.array([0, 1, 0, 1, 0, 0])
    _, r_whole, _ = range_based_prf(whole, y, cardinality="reciprocal")
    _, r_split, _ = range_based_prf(split, y, cardinality="reciprocal")
    assert r_split < r_whole


def test_range_based_no_prediction_is_zero():
    y = np.array([0, 1, 1, 0])
    p, r, f = range_based_prf(np.zeros_like(y), y)
    assert (p, r, f) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- событийные
def test_event_metrics_delay_and_false_alarms():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0])
    pred = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    m = event_metrics(pred, y)
    assert m["n_events"] == 2
    assert m["event_recall"] == pytest.approx(0.5)   # обнаружено 1 из 2 событий
    assert m["mean_delay"] == pytest.approx(1.0)     # сработало на 2-й точке события
    assert m["n_false_alarms"] == 1                  # срабатывание в точке 0


def test_event_metrics_no_events():
    m = event_metrics(np.array([1, 0]), np.array([0, 0]))
    assert np.isnan(m["event_recall"])
    assert m["n_events"] == 0


# ---------------------------------------------------------------- point-adjust
def test_point_adjust_fills_whole_range():
    y = np.array([0, 1, 1, 1, 1, 0])
    pred = np.array([0, 0, 0, 1, 0, 0])
    adj = point_adjust(pred, y)
    assert adj.tolist() == [False, True, True, True, True, False]


def test_point_adjust_does_not_touch_false_positives():
    y = np.array([0, 0, 1, 1])
    pred = np.array([1, 0, 0, 0])
    adj = point_adjust(pred, y)
    assert adj.tolist() == [True, False, False, False]


def test_point_adjust_inflates_random_score():
    """Ключевой тест (Kim et al., AAAI 2022).

    Случайный скор при разумном пороге: честный F1 низкий (порядка доли аномалий),
    а F1 под point-adjust — близок к единице, потому что длинные аномальные
    отрезки целиком засчитываются за одно случайное попадание.
    """
    rng = np.random.default_rng(0)
    n, n_events, event_len = 10_000, 20, 100
    y = np.zeros(n, dtype=int)
    starts = rng.choice(np.arange(0, n - event_len, event_len * 2), n_events, replace=False)
    for s in starts:
        y[s:s + event_len] = 1

    score = rng.random(n)
    threshold = np.quantile(score, 0.95)          # 5% точек объявлены аномалиями
    pred = (score >= threshold).astype(int)

    _, _, f1_honest = point_wise_prf(pred, y)
    _, _, f1_pa = point_wise_prf(point_adjust(pred, y), y)

    assert f1_honest < 0.25, f"честный F1 случайного скора должен быть низким, получено {f1_honest}"
    assert f1_pa > 0.90, f"F1 под point-adjust должен быть завышен, получено {f1_pa}"
    assert f1_pa > 3 * f1_honest


# ---------------------------------------------------------------- сводная оценка
def test_evaluate_runs_and_is_consistent():
    rng = np.random.default_rng(1)
    n = 2_000
    y = np.zeros(n, dtype=int)
    y[500:560] = 1
    y[1200:1260] = 1
    score = rng.normal(0, 1, n) + y * 4.0           # хорошо разделимый скор
    res = evaluate(score, y, threshold=2.0)
    d = res.to_dict()

    assert 0.0 <= d["f1"] <= 1.0
    assert d["roc_auc"] > 0.95
    assert d["pr_auc"] > 0.5
    assert d["n_events"] == 2
    assert d["f1_point_adjust"] >= d["f1"]          # point-adjust не может занижать
    assert set(d) >= {"roc_auc", "pr_auc", "f1", "range_f1", "event_recall", "mean_delay"}


def test_evaluate_threshold_monotonicity():
    """Повышение порога не увеличивает число предсказанных аномалий."""
    rng = np.random.default_rng(2)
    n = 1_000
    y = np.zeros(n, dtype=int)
    y[300:330] = 1
    score = rng.normal(0, 1, n) + y * 3.0
    lo = evaluate(score, y, threshold=0.5)
    hi = evaluate(score, y, threshold=2.5)
    assert lo.recall >= hi.recall
