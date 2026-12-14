"""Тесты моделей: контракт интерфейса и способность находить явную аномалию."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.baselines import L2Norm, NearestNeighbor, PCAReconstruction, RandomScore
from src.models.classic import IsolationForestDetector, LOFDetector, OCSVMDetector
from src.eval.metrics import threshold_free

BASIC = [RandomScore, L2Norm, NearestNeighbor, PCAReconstruction,
         IsolationForestDetector, LOFDetector, OCSVMDetector]


def _easy_problem(seed: int = 0, n_tr: int = 1500, n_te: int = 600, d: int = 5):
    """Нормальный режим — шум вокруг нуля; аномалия — сдвиг среднего."""
    rng = np.random.default_rng(seed)
    train = rng.normal(0, 1, (n_tr, d))
    test = rng.normal(0, 1, (n_te, d))
    label = np.zeros(n_te, dtype=int)
    test[300:380] += 6.0
    label[300:380] = 1
    return train, test, label


@pytest.mark.parametrize("cls", BASIC, ids=[c.__name__ for c in BASIC])
def test_contract_shapes(cls):
    train, test, _ = _easy_problem()
    det = cls(window=5)
    assert det.fit(train) is det
    s = det.score(test)
    assert s.shape == (len(test),)
    assert np.isfinite(s).all()


@pytest.mark.parametrize("cls", BASIC, ids=[c.__name__ for c in BASIC])
def test_accepts_segment_list(cls):
    train, test, _ = _easy_problem()
    det = cls(window=5).fit([train[:700], train[700:]])
    assert det.score(test).shape == (len(test),)
    # score_segments склеивает поточечные скоры сегментов
    seg = det.score_segments([test[:200], test[200:]])
    assert seg.shape == (len(test),)


@pytest.mark.parametrize("cls", [c for c in BASIC if c is not RandomScore],
                         ids=[c.__name__ for c in BASIC if c is not RandomScore])
def test_detects_obvious_shift(cls):
    """Любой разумный детектор должен находить сдвиг на 6 сигм."""
    train, test, label = _easy_problem()
    det = cls(window=5).fit(train)
    auc = threshold_free(det.score(test), label)["pr_auc"]
    assert auc > 0.5, f"{cls.__name__}: PR-AUC {auc:.3f} при доле аномалий 0.13"


def test_random_score_is_uninformative():
    train, test, label = _easy_problem()
    det = RandomScore(window=5).fit(train)
    assert threshold_free(det.score(test), label)["roc_auc"] == pytest.approx(0.5, abs=0.1)


def test_random_score_is_reproducible():
    train, test, _ = _easy_problem()
    a = RandomScore(window=5, random_state=7).fit(train).score(test)
    b = RandomScore(window=5, random_state=7).fit(train).score(test)
    assert np.array_equal(a, b)


def test_pca_selects_fewer_components_than_features():
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1, (1000, 1))
    train = np.hstack([base, base * 2 + 1e-6, base * -3, rng.normal(0, 1, (1000, 1))])
    det = PCAReconstruction(window=1, var_ratio=0.9).fit(train)
    assert 1 <= det.n_components_ < train.shape[1]


@pytest.mark.parametrize("cls", BASIC, ids=[c.__name__ for c in BASIC])
def test_short_series_does_not_crash(cls):
    """Ряд короче окна дополняется, а не ломает модель."""
    train, _, _ = _easy_problem()
    det = cls(window=20).fit(train)
    assert det.score(np.zeros((3, 5))).shape == (3,)


# --------------------------------------------------------------- групповой прогон
def test_run_group_matches_run_one():
    """Однократное обучение на группу должно давать те же числа, что и
    переобучение на каждую сущность: иначе оптимизация меняет результаты."""
    from src.eval.protocol import Split
    from src.models.classic import IsolationForestDetector
    from src.runner import group_by_training, run_group, run_one

    rng = np.random.default_rng(5)
    train_segments = [rng.normal(0, 1, (800, 4)), rng.normal(0, 1, (800, 4))]
    val_segments = [rng.normal(0, 1, (400, 4))]
    splits = []
    for i in range(3):
        test = rng.normal(0, 1, (700, 4))
        label = np.zeros(700, dtype=int)
        test[400:500] += 5.0
        label[400:500] = 1
        splits.append(Split(train_segments=train_segments, val_segments=val_segments,
                            test=test, test_label=label, name=f"T/e{i}"))

    factory = lambda: IsolationForestDetector(window=5, random_state=0)  # noqa: E731
    grouped = run_group(splits, factory, seed=0)
    assert len(group_by_training(splits)) == 1

    for sp, g in zip(splits, grouped):
        o = run_one(sp, factory, seed=0)
        assert g.metrics["pr_auc"] == pytest.approx(o.metrics["pr_auc"], abs=1e-9)
        assert g.metrics["f1"] == pytest.approx(o.metrics["f1"], abs=1e-9)
        assert g.metrics["threshold"] == pytest.approx(o.metrics["threshold"], abs=1e-9)


def test_run_group_rejects_mixed_training_sets():
    from src.eval.protocol import Split
    from src.models.baselines import L2Norm
    from src.runner import run_group

    rng = np.random.default_rng(6)
    mk = lambda: Split(train_segments=[rng.normal(0, 1, (300, 3))],  # noqa: E731
                       val_segments=[rng.normal(0, 1, (150, 3))],
                       test=rng.normal(0, 1, (400, 3)),
                       test_label=np.zeros(400, dtype=int), name="T/x")
    with pytest.raises(ValueError):
        run_group([mk(), mk()], lambda: L2Norm(window=3), seed=0)
