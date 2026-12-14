"""Тесты статистического модуля на данных с заранее известным ответом."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.stats import (  # noqa: E402
    critical_difference_table, friedman_nemenyi, pivot_metric, wilcoxon_pairs,
)


def _table(seed: int = 0, n: int = 30) -> pd.DataFrame:
    """A устойчиво лучше B, B лучше C; D — копия C со случайным шумом."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.05, n)
    return pd.DataFrame({
        "A": np.clip(base + 0.20, 0, 1),
        "B": np.clip(base + 0.10, 0, 1),
        "C": np.clip(base, 0, 1),
        "D": np.clip(base + rng.normal(0, 0.005, n), 0, 1),
    }, index=[f"e{i}" for i in range(n)])


def test_pivot_averages_seeds():
    raw = pd.DataFrame({
        "entity": ["e1", "e1", "e2", "e2"],
        "model": ["A", "A", "A", "A"],
        "seed": [0, 1, 0, 1],
        "f1": [0.2, 0.4, 0.6, 0.8],
    })
    t = pivot_metric(raw, "f1")
    assert t.loc["e1", "A"] == pytest.approx(0.3)
    assert t.loc["e2", "A"] == pytest.approx(0.7)


def test_pivot_missing_metric_raises():
    raw = pd.DataFrame({"entity": ["e1"], "model": ["A"], "f1": [0.5]})
    with pytest.raises(KeyError):
        pivot_metric(raw, "pr_auc")


def test_friedman_detects_real_differences():
    res = friedman_nemenyi(_table())
    assert res.significant
    # ранг 1 — лучший; A должен быть первым
    assert res.mean_ranks.index[0] == "A"
    assert res.mean_ranks["A"] < res.mean_ranks["B"] < res.mean_ranks["C"]
    assert res.n_methods == 4 and res.n_entities == 30
    assert res.critical_difference > 0


def test_friedman_no_difference_when_methods_identical():
    rng = np.random.default_rng(1)
    base = rng.normal(0.5, 0.1, 40)
    t = pd.DataFrame({"A": base, "B": base.copy(), "C": base.copy()})
    res = friedman_nemenyi(t)
    assert not res.significant
    assert res.p_value == pytest.approx(1.0)   # не NaN


def test_higher_is_better_flag_inverts_ranking():
    t = _table()
    best_high = friedman_nemenyi(t, higher_is_better=True).mean_ranks.index[0]
    best_low = friedman_nemenyi(t, higher_is_better=False).mean_ranks.index[0]
    assert best_high == "A"
    assert best_low == "C"


def test_friedman_needs_enough_data():
    with pytest.raises(ValueError):
        friedman_nemenyi(pd.DataFrame({"A": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError):
        friedman_nemenyi(pd.DataFrame({"A": [1.0, 2.0], "B": [2.0, 1.0]}))


def test_wilcoxon_finds_better_method_and_tie():
    out = wilcoxon_pairs(_table(), baseline="C")
    row_a = out[out.model == "A"].iloc[0]
    row_d = out[out.model == "D"].iloc[0]
    assert row_a["median_diff"] > 0.15
    assert bool(row_a["significant_0.05"])
    # D отличается от C только шумом -> разность около нуля
    assert abs(row_d["median_diff"]) < 0.01


def test_holm_correction_is_monotone_and_not_smaller_than_raw():
    out = wilcoxon_pairs(_table(), baseline="C")
    assert (out["p_holm"].to_numpy() >= out["p_raw"].to_numpy() - 1e-12).all()
    assert (np.diff(out["p_holm"].to_numpy()) >= -1e-12).all()


def test_critical_difference_table_groups_similar_methods():
    res = friedman_nemenyi(_table())
    cd = critical_difference_table(res)
    assert set(cd.model) == {"A", "B", "C", "D"}
    # C и D почти идентичны -> должны попасть в одну группу
    row_c = cd[cd.model == "C"].iloc[0]["not_distinguishable_from"]
    assert "D" in row_c
