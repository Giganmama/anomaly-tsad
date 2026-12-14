"""
metrics.py — метрики качества обнаружения аномалий во временных рядах.

Модуль реализует несколько семейств метрик, поскольку ни одно из них по отдельности
не даёт полной картины (см. Kim et al., AAAI 2022; Huet et al., KDD 2022):

1. Беспороговые поточечные: ROC-AUC, PR-AUC (average precision).
2. Пороговые поточечные: precision, recall, F1.
3. Диапазонные (range-based) precision/recall по Tatbul et al., NeurIPS 2018.
4. Affiliation precision/recall по Huet et al., KDD 2022 (внешний пакет).
5. Событийные: доля обнаруженных аномальных событий и задержка обнаружения.
6. Point-adjust F1 — ТОЛЬКО для демонстрации завышающего эффекта этого протокола;
   как метрика качества в работе не используется.

Везде: y_true — бинарный вектор (1 = аномалия), y_pred — бинарный вектор предсказаний,
score — вещественный вектор аномальности (больше = аномальнее).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


# ---------------------------------------------------------------------------
# Работа с диапазонами
# ---------------------------------------------------------------------------
def ranges(binary: np.ndarray) -> list[tuple[int, int]]:
    """Непрерывные участки единиц -> список (start, end), границы включительно."""
    b = np.asarray(binary).astype(bool).astype(np.int8)
    if b.size == 0:
        return []
    d = np.diff(np.concatenate([[0], b, [0]]))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
    """Размер пересечения двух отрезков (в точках)."""
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return max(0, hi - lo + 1)


# ---------------------------------------------------------------------------
# 1-2. Поточечные метрики
# ---------------------------------------------------------------------------
def threshold_free(score: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Метрики, не зависящие от выбора порога."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, dtype=float)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    return {
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pr_auc": float(average_precision_score(y_true, score)),
    }


def point_wise_prf(y_pred: np.ndarray, y_true: np.ndarray) -> tuple[float, float, float]:
    """Обычные поточечные precision, recall, F1."""
    p = np.asarray(y_pred).astype(bool)
    t = np.asarray(y_true).astype(bool)
    tp = int(np.sum(p & t))
    fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------------------
# 3. Диапазонные метрики (Tatbul et al., NeurIPS 2018)
# ---------------------------------------------------------------------------
def _cardinality_factor(r: tuple[int, int], others: list[tuple[int, int]],
                        mode: Literal["one", "reciprocal"]) -> float:
    """Штраф за фрагментацию: сколько отрезков другого множества перекрывают r."""
    n = sum(1 for o in others if _overlap(r, o) > 0)
    if n <= 1 or mode == "one":
        return 1.0
    return 1.0 / n


def _positional_weight(r: tuple[int, int], overlap_seg: tuple[int, int],
                       bias: Literal["flat", "front", "back", "middle"]) -> float:
    """Доля отрезка r, покрытая overlap_seg, с учётом позиционного смещения.

    'flat' — все точки равноценны; 'front' — ранние точки важнее (полезно, когда
    важна скорость обнаружения)."""
    length = r[1] - r[0] + 1
    if bias == "flat":
        w = np.ones(length)
    elif bias == "front":
        w = np.arange(length, 0, -1, dtype=float)
    elif bias == "back":
        w = np.arange(1, length + 1, dtype=float)
    elif bias == "middle":
        half = length / 2.0
        idx = np.arange(length, dtype=float)
        w = np.minimum(idx + 1, length - idx)
    else:
        raise ValueError(f"неизвестный bias: {bias}")
    total = w.sum()
    if total == 0:
        return 0.0
    lo = max(overlap_seg[0], r[0]) - r[0]
    hi = min(overlap_seg[1], r[1]) - r[0]
    if hi < lo:
        return 0.0
    return float(w[lo:hi + 1].sum() / total)


def range_based_prf(y_pred: np.ndarray, y_true: np.ndarray, alpha: float = 0.0,
                    bias: Literal["flat", "front", "back", "middle"] = "flat",
                    cardinality: Literal["one", "reciprocal"] = "reciprocal"
                    ) -> tuple[float, float, float]:
    """Range-based precision/recall/F1 (Tatbul et al., NeurIPS 2018).

    alpha — вес «награды за существование» в recall: доля балла, которую отрезок
    истинной аномалии получает за сам факт обнаружения хотя бы одной точки.
    Для precision награда за существование не используется (так в оригинале).
    """
    R = ranges(y_true)
    P = ranges(y_pred)

    def score(target: list, other: list, use_existence: bool) -> float:
        if not target:
            return 0.0
        total = 0.0
        for r in target:
            overlaps = [o for o in other if _overlap(r, o) > 0]
            existence = 1.0 if overlaps else 0.0
            ov = sum(_positional_weight(r, o, bias) for o in overlaps)
            ov *= _cardinality_factor(r, other, cardinality)
            total += (alpha * existence + (1 - alpha) * ov) if use_existence else ov
        return total / len(target)

    rec = score(R, P, use_existence=True)
    prec = score(P, R, use_existence=False)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


# ---------------------------------------------------------------------------
# 4. Affiliation-метрики (Huet et al., KDD 2022) — официальная реализация
# ---------------------------------------------------------------------------
def affiliation_prf(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Обёртка над пакетом affiliation-metrics.

    Если пакет не установлен или входные данные вырождены, возвращает NaN:
    молчаливой подмены другой метрикой не происходит.
    """
    nan = {"aff_precision": float("nan"), "aff_recall": float("nan"), "aff_f1": float("nan")}
    if np.sum(y_true) == 0 or np.sum(y_pred) == 0:
        return nan
    try:
        from affiliation.generics import convert_vector_to_events
        from affiliation.metrics import pr_from_events
    except ImportError:
        return nan
    events_pred = convert_vector_to_events(np.asarray(y_pred).astype(int).tolist())
    events_true = convert_vector_to_events(np.asarray(y_true).astype(int).tolist())
    if not events_pred or not events_true:
        return nan
    res = pr_from_events(events_pred, events_true, (0, len(y_true)))
    p, r = float(res["precision"]), float(res["recall"])
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"aff_precision": p, "aff_recall": r, "aff_f1": f1}


# ---------------------------------------------------------------------------
# 5. Событийные метрики
# ---------------------------------------------------------------------------
def event_metrics(y_pred: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Доля обнаруженных событий, средняя задержка обнаружения и частота ложных тревог.

    Событие считается обнаруженным, если внутри его интервала есть хотя бы одна
    положительная точка предсказания. Задержка — число точек от начала события до
    первого срабатывания (считается только по обнаруженным событиям).
    Ложные тревоги — предсказанные отрезки, не пересекающиеся ни с одним событием.
    """
    R = ranges(y_true)
    P = ranges(y_pred)
    p = np.asarray(y_pred).astype(bool)
    if not R:
        return {"event_recall": float("nan"), "mean_delay": float("nan"),
                "n_events": 0, "n_false_alarms": int(len(P))}
    detected, delays = 0, []
    for s, e in R:
        hit = np.flatnonzero(p[s:e + 1])
        if hit.size:
            detected += 1
            delays.append(int(hit[0]))
    false_alarms = sum(1 for q in P if all(_overlap(q, r) == 0 for r in R))
    return {
        "event_recall": detected / len(R),
        "mean_delay": float(np.mean(delays)) if delays else float("nan"),
        "n_events": len(R),
        "n_false_alarms": int(false_alarms),
    }


# ---------------------------------------------------------------------------
# 6. Point-adjust — только для демонстрации
# ---------------------------------------------------------------------------
def point_adjust(y_pred: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Протокол point-adjust (Xu et al., WWW 2018): если внутри истинного аномального
    отрезка предсказана хотя бы одна точка, ВЕСЬ отрезок помечается как обнаруженный.

    Kim et al. (AAAI 2022) показали, что под этим протоколом случайный скор достигает
    уровня SOTA. В работе метрика считается исключительно для воспроизведения этого
    эффекта и не используется для сравнения моделей.
    """
    adjusted = np.asarray(y_pred).astype(bool).copy()
    for s, e in ranges(y_true):
        if adjusted[s:e + 1].any():
            adjusted[s:e + 1] = True
    return adjusted


# ---------------------------------------------------------------------------
# Сводная оценка
# ---------------------------------------------------------------------------
@dataclass
class EvalResult:
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    range_precision: float
    range_recall: float
    range_f1: float
    aff_precision: float
    aff_recall: float
    aff_f1: float
    event_recall: float
    mean_delay: float
    n_events: int
    n_false_alarms: int
    f1_point_adjust: float
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate(score: np.ndarray, y_true: np.ndarray, threshold: float) -> EvalResult:
    """Полная оценка одного прогона при заданном пороге."""
    score = np.asarray(score, dtype=float)
    y_true = np.asarray(y_true).astype(int)
    y_pred = (score >= threshold).astype(int)

    tf = threshold_free(score, y_true)
    prec, rec, f1 = point_wise_prf(y_pred, y_true)
    rp, rr, rf = range_based_prf(y_pred, y_true)
    aff = affiliation_prf(y_pred, y_true)
    ev = event_metrics(y_pred, y_true)
    _, _, f1_pa = point_wise_prf(point_adjust(y_pred, y_true), y_true)

    return EvalResult(
        roc_auc=tf["roc_auc"], pr_auc=tf["pr_auc"],
        precision=prec, recall=rec, f1=f1,
        range_precision=rp, range_recall=rr, range_f1=rf,
        aff_precision=aff["aff_precision"], aff_recall=aff["aff_recall"], aff_f1=aff["aff_f1"],
        event_recall=ev["event_recall"], mean_delay=ev["mean_delay"],
        n_events=ev["n_events"], n_false_alarms=ev["n_false_alarms"],
        f1_point_adjust=f1_pa, threshold=float(threshold),
    )
