"""Тесты нейросетевых моделей.

Обучение ограничено несколькими эпохами: цель тестов — проверить контракт,
воспроизводимость и способность находить очевидную аномалию, а не достичь
наилучшего качества.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.metrics import threshold_free
from src.models.forecast import LSTMForecaster, NaivePersistence
from src.models.recon import TORCH_AVAILABLE, LSTMAutoEncoder, USAD

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="нужен PyTorch")

NEURAL = [LSTMAutoEncoder, USAD, LSTMForecaster]
FAST = dict(epochs=8, patience=3, prefer_gpu=False)


def _problem(seed: int = 0):
    rng = np.random.default_rng(seed)
    train = rng.normal(0, 1, (1200, 4))
    test = rng.normal(0, 1, (500, 4))
    label = np.zeros(500, dtype=int)
    test[250:320] += 6.0
    label[250:320] = 1
    return train, test, label


@pytest.mark.parametrize("cls", NEURAL, ids=[c.__name__ for c in NEURAL])
def test_contract(cls):
    train, test, _ = _problem()
    det = cls(window=10, **FAST)
    assert det.fit(train) is det
    s = det.score(test)
    assert s.shape == (len(test),) and np.isfinite(s).all()


@pytest.mark.parametrize("cls", NEURAL, ids=[c.__name__ for c in NEURAL])
def test_detects_obvious_shift(cls):
    train, test, label = _problem()
    det = cls(window=10, **FAST).fit(train)
    pr = threshold_free(det.score(test), label)["pr_auc"]
    assert pr > 0.5, f"{cls.__name__}: PR-AUC {pr:.3f} при доле аномалий 0.14"


@pytest.mark.parametrize("cls", NEURAL, ids=[c.__name__ for c in NEURAL])
def test_reproducible_with_same_seed(cls):
    train, test, _ = _problem()
    a = cls(window=10, random_state=3, **FAST).fit(train).score(test)
    b = cls(window=10, random_state=3, **FAST).fit(train).score(test)
    assert np.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("cls", NEURAL, ids=[c.__name__ for c in NEURAL])
def test_early_stopping_records_history(cls):
    train, _, _ = _problem()
    det = cls(window=10, **FAST).fit(train)
    assert len(det.history_) >= 1
    assert {"epoch", "train_loss", "val_loss"} <= set(det.history_[0])
    assert all(np.isfinite(h["val_loss"]) for h in det.history_)


def test_usad_epoch_counter_advances():
    """Веса состязательных слагаемых USAD зависят от номера эпохи."""
    train, _, _ = _problem()
    det = USAD(window=10, **FAST).fit(train)
    assert det._epoch >= 2


def test_forecaster_rejects_window_one():
    with pytest.raises(ValueError):
        LSTMForecaster(window=1, **FAST)


def test_persistence_needs_no_training():
    train, test, _ = _problem()
    det = NaivePersistence(window=2)
    assert det.fit(train).score(test).shape == (len(test),)


def test_accepts_segment_list():
    train, test, _ = _problem()
    det = LSTMAutoEncoder(window=10, **FAST).fit([train[:600], train[600:]])
    assert det.score(test).shape == (len(test),)
