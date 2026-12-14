"""
classic.py — классические методы обнаружения аномалий без учителя.

Isolation Forest, LOF и One-Class SVM — те же методы, что применялись в КНИР
предыдущего семестра на табличных данных. Здесь они переносятся на временные ряды
через скользящие окна и оцениваются в том же протоколе, что и нейросетевые модели.
Это даёт честную точку отсчёта: прирост качества нейросетей измеряется
относительно методов, которые студент уже применял ранее.

Все три метода возвращают «решающую функцию», у которой большие значения
соответствуют нормальным наблюдениям, поэтому скор берётся со знаком минус.
"""
from __future__ import annotations

import numpy as np

from .base import WindowDetector, flatten_windows


class IsolationForestDetector(WindowDetector):
    """Изолирующий лес (Liu, Ting, Zhou, ICDM 2008).

    Аномалия изолируется случайными разбиениями за меньшее число шагов, чем
    нормальное наблюдение; скор — средняя глубина изоляции по ансамблю деревьев.
    """

    name = "IForest"

    def __init__(self, window: int = 1, n_estimators: int = 100,
                 max_samples: int | str = "auto", random_state: int = 0,
                 max_train_windows: int | None = 20000, **kw) -> None:
        super().__init__(window=window, random_state=random_state,
                         max_train_windows=max_train_windows, **kw)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self._model = None

    def _fit_windows(self, w: np.ndarray) -> None:
        from sklearn.ensemble import IsolationForest
        self._model = IsolationForest(
            n_estimators=self.n_estimators, max_samples=self.max_samples,
            random_state=self.random_state, n_jobs=-1)
        self._model.fit(flatten_windows(w))

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return -self._model.score_samples(flatten_windows(w))


class LOFDetector(WindowDetector):
    """Local Outlier Factor (Breunig et al., SIGMOD 2000).

    Сравнивает локальную плотность наблюдения с плотностью его соседей, поэтому
    находит аномалии в областях разной плотности. Используется в режиме novelty:
    модель обучается на нормальных данных и применяется к новым.
    """

    name = "LOF"

    def __init__(self, window: int = 1, n_neighbors: int = 20,
                 max_train_windows: int | None = 10000, **kw) -> None:
        super().__init__(window=window, max_train_windows=max_train_windows, **kw)
        self.n_neighbors = n_neighbors
        self._model = None

    def _fit_windows(self, w: np.ndarray) -> None:
        from sklearn.neighbors import LocalOutlierFactor
        x = flatten_windows(w)
        k = min(self.n_neighbors, max(1, len(x) - 1))
        self._model = LocalOutlierFactor(n_neighbors=k, novelty=True, n_jobs=-1)
        self._model.fit(x)

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return -self._model.score_samples(flatten_windows(w))


class OCSVMDetector(WindowDetector):
    """One-Class SVM (Schölkopf et al., 2001).

    Строит границу, отделяющую область нормальных данных от остального
    пространства. Сложность обучения близка к квадратичной, поэтому обучающая
    выборка прореживается (см. max_train_windows).
    """

    name = "OC-SVM"

    def __init__(self, window: int = 1, nu: float = 0.05, gamma: str | float = "scale",
                 max_train_windows: int | None = 5000, **kw) -> None:
        super().__init__(window=window, max_train_windows=max_train_windows, **kw)
        self.nu = nu
        self.gamma = gamma
        self._model = None

    def _fit_windows(self, w: np.ndarray) -> None:
        from sklearn.svm import OneClassSVM
        self._model = OneClassSVM(nu=self.nu, gamma=self.gamma, kernel="rbf")
        self._model.fit(flatten_windows(w))

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return -self._model.score_samples(flatten_windows(w))
