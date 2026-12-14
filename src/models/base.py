"""
base.py — общий интерфейс детекторов аномалий.

Все модели в работе приводятся к одному контракту:

    det = Detector(...)
    det.fit(train)                # train: (T, D), только нормальный режим
    scores = det.score(x)         # (T,) -> поточечный скор, больше = аномальнее

Такой контракт позволяет прогонять любую модель через один и тот же протокол
оценки и исключает ситуацию, когда модели сравниваются в разных условиях.

Оконные модели наследуются от WindowDetector: они работают со скользящими окнами,
а перевод скоров окон в поточечные выполняется единообразно (см. protocol.py).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import numpy as np

from ..eval.protocol import sliding_windows, window_scores_to_points


class Detector(ABC):
    """Базовый детектор, работающий с отдельными наблюдениями."""

    name: str = "detector"
    #: True, если модель использует GPU (влияет на замеры в разделе о потоке)
    uses_gpu: bool = False

    @abstractmethod
    def fit(self, train: np.ndarray | list[np.ndarray]) -> "Detector":
        """train — непрерывный ряд или список непрерывных сегментов."""
        ...

    @abstractmethod
    def score(self, x: np.ndarray) -> np.ndarray:
        """Поточечный скор для ОДНОГО непрерывного ряда."""
        ...

    def score_segments(self, segments: list[np.ndarray]) -> np.ndarray:
        """Скоры для списка сегментов, посчитанные независимо и склеенные.

        Каждый сегмент обрабатывается отдельно, поэтому окна никогда не
        пересекают границу между разными прогонами.
        """
        return np.concatenate([self.score(seg) for seg in segments])

    def __repr__(self) -> str:
        return f"<{self.name}>"


class WindowDetector(Detector):
    """Детектор, работающий со скользящими окнами фиксированной длины.

    Наследник реализует _fit_windows / _score_windows, получая массивы вида
    (N, window, D). Нарезка окон, их схлопывание в поточечные скоры и
    ограничение объёма обучающей выборки реализованы здесь.
    """

    def __init__(self, window: int = 1, stride: int = 1,
                 reduce: Literal["last", "mean", "max"] = "mean",
                 max_train_windows: int | None = None,
                 random_state: int = 0) -> None:
        self.window = int(window)
        self.stride = int(stride)
        self.reduce = reduce
        self.max_train_windows = max_train_windows
        self.random_state = random_state

    # --- переопределяется наследником -------------------------------------
    @abstractmethod
    def _fit_windows(self, w: np.ndarray) -> None:
        ...

    @abstractmethod
    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        ...

    # --- общая логика ------------------------------------------------------
    def _subsample(self, w: np.ndarray) -> np.ndarray:
        """Ограничивает число обучающих окон.

        Нужно для методов с квадратичной сложностью (One-Class SVM, LOF):
        на полном SMD они считались бы часами. Прореживание равномерное по
        времени, а не случайное, чтобы сохранить представленность всех режимов.
        """
        if self.max_train_windows is None or len(w) <= self.max_train_windows:
            return w
        idx = np.linspace(0, len(w) - 1, self.max_train_windows).astype(int)
        return w[idx]

    def fit(self, train: np.ndarray | list[np.ndarray]) -> "WindowDetector":
        segments = [train] if isinstance(train, np.ndarray) else list(train)
        w = np.concatenate([sliding_windows(seg, self.window, self.stride)
                            for seg in segments])
        self._fit_windows(self._subsample(w))
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        w = sliding_windows(x, self.window, self.stride)
        s = np.asarray(self._score_windows(w), dtype=np.float64).ravel()
        return window_scores_to_points(s, len(x), self.window, self.stride, self.reduce)


def flatten_windows(w: np.ndarray) -> np.ndarray:
    """(N, window, D) -> (N, window*D) для методов, не понимающих время."""
    return w.reshape(len(w), -1)
