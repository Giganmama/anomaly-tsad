"""
forecast.py — прогнозный детектор аномалий.

Модель учится предсказывать следующее наблюдение по предыдущим. На нормальных
данных прогноз точен; при аномалии процесс отклоняется от выученной динамики, и
ошибка прогноза растёт. Скор аномальности — квадрат ошибки прогноза.

Отличие от реконструкционного подхода принципиально: автоэнкодер видит всё окно
целиком, включая аномальную точку, и может научиться восстанавливать и её.
Прогнозная модель аномальную точку не видит — она предсказывает её по прошлому,
поэтому для резких изменений режима отклик обычно быстрее. Зато на плавном
дрейфе прогнозная модель слабее: она постепенно подстраивается под новое
поведение. Это различие проверяется в экспериментах.
"""
from __future__ import annotations

import numpy as np

from .base import WindowDetector
from .recon import TORCH_AVAILABLE, _TorchWindowDetector

if TORCH_AVAILABLE:
    import torch
    from torch import nn


class _LSTMForecaster(nn.Module if TORCH_AVAILABLE else object):
    """LSTM, предсказывающая следующий вектор наблюдений по окну истории."""

    def __init__(self, n_features: int, hidden: int, layers: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True)
        self.out = nn.Linear(hidden, n_features)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        h, _ = self.lstm(x)
        return self.out(h[:, -1, :])


class LSTMForecaster(_TorchWindowDetector):
    """Детектор на основе ошибки прогноза следующего наблюдения.

    Окно длины window разделяется: первые window-1 точек — история, последняя —
    цель прогноза. Скор окна равен среднеквадратичной ошибке прогноза этой
    последней точки, поэтому при reduce="last" скор естественно привязывается
    к моменту времени, в который принимается решение.
    """

    name = "LSTM-Pred"

    def __init__(self, window: int = 10, hidden: int = 64, layers: int = 1,
                 reduce: str = "last", **kw) -> None:
        if window < 2:
            raise ValueError("для прогноза нужно окно длиной не менее 2")
        super().__init__(window=window, reduce=reduce, **kw)
        self.layers = layers
        self.hidden = hidden

    def _build(self, n_features: int) -> "nn.Module":
        return _LSTMForecaster(n_features, self.hidden, self.layers)

    @staticmethod
    def _split(batch):
        return batch[:, :-1, :], batch[:, -1, :]

    def _loss(self, batch):
        history, target = self._split(batch)
        return torch.mean((self.model(history) - target) ** 2)

    def _anomaly_score(self, batch):
        history, target = self._split(batch)
        return torch.mean((self.model(history) - target) ** 2, dim=1)


class NaivePersistence(WindowDetector):
    """Контрольный прогноз «следующее равно предыдущему».

    Нужен по той же причине, что и тривиальные baselines для реконструкции:
    если LSTM-прогноз не превосходит повторение последнего значения, вся
    рекуррентная модель в этой задаче не нужна. Метод не обучается.
    """

    name = "Persistence"

    def __init__(self, window: int = 2, reduce: str = "last", **kw) -> None:
        super().__init__(window=max(2, window), reduce=reduce, **kw)

    def _fit_windows(self, w: np.ndarray) -> None:
        return None

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return np.mean((w[:, -1, :] - w[:, -2, :]) ** 2, axis=1)
