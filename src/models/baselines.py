"""
baselines.py — тривиальные контрольные методы.

Sarfraz et al. (ICML 2024) показали, что во многих публикациях сложные нейросетевые
детекторы не превосходят элементарных базовых методов, и что без таких контролей
сравнение моделей не имеет смысла. Поэтому в каждом эксперименте участвуют:

  RandomScore   — случайный скор; нижняя граница, проверка метрик и протокола;
  L2Norm        — норма нормированного наблюдения; ловит простые выбросы;
  NearestNeighbor — расстояние до ближайшего обучающего окна;
  PCAReconstruction — ошибка восстановления после проекции на главные компоненты.

PCA здесь важен не только как baseline: линейный автоэнкодер с MSE-функцией потерь
сходится к подпространству главных компонент (Baldi & Hornik, 1989), поэтому PCA
показывает, какую часть качества нейросетевого автоэнкодера даёт уже линейная часть.
"""
from __future__ import annotations

import numpy as np

from .base import WindowDetector, flatten_windows


class RandomScore(WindowDetector):
    """Случайный скор, не зависящий от данных.

    Служит контролем: если метрика присваивает этому методу высокое качество,
    значит, метрика непригодна (именно так ведёт себя F1 под point-adjust).
    """

    name = "Random"

    def __init__(self, window: int = 1, random_state: int = 0, **kw) -> None:
        super().__init__(window=window, random_state=random_state, **kw)
        self._rng = np.random.default_rng(random_state)

    def _fit_windows(self, w: np.ndarray) -> None:
        return None

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return self._rng.random(len(w))


class L2Norm(WindowDetector):
    """Средняя по окну L2-норма нормированного наблюдения.

    Данные нормированы по статистикам обучения, поэтому большая норма означает
    отклонение от типичного режима. Метод не обучается вовсе.
    """

    name = "L2"

    def _fit_windows(self, w: np.ndarray) -> None:
        return None

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        return np.linalg.norm(w, axis=2).mean(axis=1)


class NearestNeighbor(WindowDetector):
    """Расстояние до ближайшего обучающего окна.

    Непараметрический метод: аномалия — это то, что не похоже ни на один
    фрагмент нормального режима.
    """

    name = "1-NN"

    def __init__(self, window: int = 1, max_train_windows: int | None = 5000, **kw) -> None:
        super().__init__(window=window, max_train_windows=max_train_windows, **kw)
        self._nn = None

    def _fit_windows(self, w: np.ndarray) -> None:
        from sklearn.neighbors import NearestNeighbors
        self._nn = NearestNeighbors(n_neighbors=1, algorithm="auto")
        self._nn.fit(flatten_windows(w))

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        dist, _ = self._nn.kneighbors(flatten_windows(w), n_neighbors=1)
        return dist.ravel()


class PCAReconstruction(WindowDetector):
    """Ошибка восстановления после проекции на k главных компонент.

    Число компонент выбирается по доле объяснённой дисперсии (var_ratio) —
    так метод не требует ручной настройки под каждый датасет.
    """

    name = "PCA"

    def __init__(self, window: int = 1, var_ratio: float = 0.9, **kw) -> None:
        super().__init__(window=window, **kw)
        self.var_ratio = var_ratio
        self._pca = None

    def _fit_windows(self, w: np.ndarray) -> None:
        from sklearn.decomposition import PCA
        x = flatten_windows(w)
        max_comp = min(x.shape[0], x.shape[1])
        # n_components как доля дисперсии требует full-SVD; ограничиваем сверху
        self._pca = PCA(n_components=min(self.var_ratio, 0.999), svd_solver="full")
        if max_comp < 2:
            self._pca = PCA(n_components=1, svd_solver="full")
        self._pca.fit(x)

    def _score_windows(self, w: np.ndarray) -> np.ndarray:
        x = flatten_windows(w)
        recon = self._pca.inverse_transform(self._pca.transform(x))
        return np.mean((x - recon) ** 2, axis=1)

    @property
    def n_components_(self) -> int:
        return int(self._pca.n_components_) if self._pca is not None else 0
