"""
protocol.py — единый протокол экспериментального оценивания.

Основная идея: в задаче без учителя тестовая разметка недоступна, поэтому порог
обнаружения должен выбираться ТОЛЬКО по обучающим/валидационным данным, в которых
аномалий нет. Многие работы вместо этого подбирают порог, максимизирующий F1 на
тесте; такой «оракульный» порог даёт завышенную оценку и в данной работе
используется исключительно как верхняя граница, явно помеченная как недостижимая
на практике.

Разбиение всегда хронологическое: перемешивание наблюдений во времени создаёт
утечку (модель видит будущее), что было одной из методических проблем КНИР
предыдущего семестра.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

ThresholdMethod = Literal["quantile", "sigma", "oracle_best_f1"]


# ---------------------------------------------------------------------------
# Разбиение
# ---------------------------------------------------------------------------
@dataclass
class Split:
    """Хронологическое разбиение одной сущности (машины / прогона / файла).

    Обучающая и валидационная части хранятся как СПИСОК сегментов, а не как один
    массив. Это принципиально: сегменты могут быть нормальными участками разных
    прогонов, и склеивать их нельзя — скользящее окно, проехавшее через стык двух
    прогонов, содержит скачок, которого в данных не было. Такие окна выглядят для
    модели как аномалии и смещают распределение скоров на валидации, из-за чего
    порог, выбранный по валидации, перестаёт срабатывать на тесте.
    """
    train_segments: list[np.ndarray]
    val_segments: list[np.ndarray]
    test: np.ndarray
    test_label: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        if not self.train_segments or not self.val_segments:
            raise ValueError("нужен хотя бы один обучающий и один валидационный сегмент")
        self.test = np.asarray(self.test)
        self.test_label = np.asarray(self.test_label).astype(int)
        if self.test.ndim != 2:
            raise ValueError(f"test должен быть двумерным, получено {self.test.shape}")
        if self.test.shape[0] != self.test_label.shape[0]:
            raise ValueError("длина test и test_label не совпадает")
        d = self.test.shape[1]
        for group in (self.train_segments, self.val_segments):
            for seg in group:
                if seg.ndim != 2 or seg.shape[1] != d:
                    raise ValueError(f"сегмент формы {seg.shape} не совпадает с test ({d} признаков)")

    @property
    def train(self) -> np.ndarray:
        """Склейка обучающих сегментов — только для оценки статистик нормировки."""
        return np.concatenate(self.train_segments)

    @property
    def val(self) -> np.ndarray:
        return np.concatenate(self.val_segments)

    @property
    def n_features(self) -> int:
        return self.test.shape[1]


def chronological_split(train_full: np.ndarray, test: np.ndarray,
                        test_label: np.ndarray, val_fraction: float = 0.2,
                        name: str = "") -> Split:
    """Отрезает последние val_fraction обучающего ряда под валидацию.

    Применимо, когда обучающие данные — один непрерывный ряд (SMD, TEP).
    Валидация берётся с конца, а не случайно: так она ближе по времени к тесту.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction должна быть в (0, 1)")
    n_val = max(1, int(round(len(train_full) * val_fraction)))
    if n_val >= len(train_full):
        raise ValueError("слишком мало обучающих данных для выделения валидации")
    return Split(train_segments=[train_full[:-n_val]], val_segments=[train_full[-n_val:]],
                 test=test, test_label=test_label, name=name)


# ---------------------------------------------------------------------------
# Нормировка
# ---------------------------------------------------------------------------
class Standardizer:
    """z-нормировка по статистикам ОБУЧАЮЩЕЙ выборки.

    Статистики теста не используются никогда — иначе возникает утечка.
    Константные признаки (нулевая дисперсия) получают масштаб 1, чтобы не делить
    на ноль; на таких признаках значение после нормировки равно нулю.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        x = np.asarray(x, dtype=np.float64)
        self.mean_ = np.nanmean(x, axis=0)
        std = np.nanstd(x, axis=0)
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer не обучен")
        out = (np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def standardize_split(split: Split) -> Split:
    """Нормирует все части по статистикам обучающих сегментов."""
    sc = Standardizer().fit(split.train)
    return Split(train_segments=[sc.transform(seg) for seg in split.train_segments],
                 val_segments=[sc.transform(seg) for seg in split.val_segments],
                 test=sc.transform(split.test), test_label=split.test_label,
                 name=split.name)


# ---------------------------------------------------------------------------
# Окна
# ---------------------------------------------------------------------------
def sliding_windows(x: np.ndarray, window: int, stride: int = 1) -> np.ndarray:
    """(T, D) -> (N, window, D). Если ряд короче окна, возвращает одно дополненное окно."""
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    if T < window:
        pad = np.repeat(x[:1], window - T, axis=0)
        return np.concatenate([pad, x], axis=0)[None, ...]
    idx = np.arange(0, T - window + 1, stride)
    return np.stack([x[i:i + window] for i in idx])


def window_scores_to_points(window_scores: np.ndarray, n_points: int,
                            window: int, stride: int = 1,
                            reduce: Literal["last", "mean", "max"] = "mean") -> np.ndarray:
    """Переводит скоры окон в поточечные скоры длины n_points.

    'mean' усредняет вклады всех окон, накрывающих точку; 'last' приписывает скор
    окна его последней точке (онлайн-режим: решение принимается по уже виденным
    данным). Точки, не покрытые ни одним окном (начало ряда), получают скор
    первого окна, чтобы длина совпадала с разметкой.
    """
    window_scores = np.asarray(window_scores, dtype=np.float64).ravel()
    out = np.full(n_points, np.nan)

    if reduce == "last":
        for k, s in enumerate(window_scores):
            end = k * stride + window - 1
            if end < n_points:
                out[end] = s
    else:
        acc = np.zeros(n_points)
        cnt = np.zeros(n_points)
        for k, s in enumerate(window_scores):
            lo = k * stride
            hi = min(lo + window, n_points)
            if lo >= n_points:
                break
            if reduce == "mean":
                acc[lo:hi] += s
                cnt[lo:hi] += 1
            else:  # max
                acc[lo:hi] = np.maximum(acc[lo:hi], s)
                cnt[lo:hi] = 1
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)

    # заполняем непокрытые точки ближайшим известным значением
    if np.isnan(out).any():
        first = window_scores[0] if window_scores.size else 0.0
        idx = np.flatnonzero(~np.isnan(out))
        if idx.size == 0:
            return np.full(n_points, float(first))
        out[:idx[0]] = out[idx[0]]
        for i in range(n_points):
            if np.isnan(out[i]):
                out[i] = out[i - 1]
    return out


# ---------------------------------------------------------------------------
# Выбор порога
# ---------------------------------------------------------------------------
def select_threshold(val_scores: np.ndarray, method: ThresholdMethod = "quantile",
                     q: float = 0.99, k: float = 3.0,
                     test_scores: np.ndarray | None = None,
                     test_label: np.ndarray | None = None) -> float:
    """Возвращает порог обнаружения.

    quantile / sigma используют только валидационные скоры (нормальный режим) —
    это рабочий, честный вариант.

    oracle_best_f1 подбирает порог по тестовой разметке. Это НЕ рабочий метод:
    он нужен только как верхняя граница достижимого качества и в таблицах
    помечается отдельно.
    """
    val_scores = np.asarray(val_scores, dtype=np.float64)
    if method == "quantile":
        return float(np.quantile(val_scores, q))
    if method == "sigma":
        return float(val_scores.mean() + k * val_scores.std())
    if method == "oracle_best_f1":
        if test_scores is None or test_label is None:
            raise ValueError("для oracle_best_f1 нужны test_scores и test_label")
        from .metrics import point_wise_prf
        ts = np.asarray(test_scores, dtype=np.float64)
        candidates = np.quantile(ts, np.linspace(0.50, 0.9999, 200))
        best_t, best_f1 = float(candidates[0]), -1.0
        for t in candidates:
            _, _, f1 = point_wise_prf((ts >= t).astype(int), test_label)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        return best_t
    raise ValueError(f"неизвестный метод выбора порога: {method}")


# ---------------------------------------------------------------------------
# Воспроизводимость
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Фиксирует генераторы случайных чисел во всех используемых библиотеках."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
