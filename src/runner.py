"""
runner.py — прогон одной модели на одной сущности по единому протоколу.

Порядок строго фиксирован, чтобы исключить утечку информации из теста:
  1) нормировка по статистикам обучающей части;
  2) обучение модели только на train;
  3) вычисление скоров на валидации (нормальный режим) и выбор порога по ним;
  4) вычисление скоров на тесте и оценка качества.

Тестовая разметка участвует только на шаге 4 — при подсчёте метрик, и отдельно
при вычислении «оракульного» порога, который помечается как верхняя граница.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .eval.metrics import evaluate
from .eval.protocol import (Split, Standardizer, select_threshold, set_seed,
                            standardize_split)
from .models.base import Detector


@dataclass
class RunResult:
    dataset: str
    entity: str
    model: str
    seed: int
    fit_seconds: float
    score_seconds: float
    metrics: dict = field(default_factory=dict)
    oracle_metrics: dict = field(default_factory=dict)

    def flat(self) -> dict:
        row = {"dataset": self.dataset, "entity": self.entity, "model": self.model,
               "seed": self.seed, "fit_seconds": self.fit_seconds,
               "score_seconds": self.score_seconds}
        row.update(self.metrics)
        row.update({f"oracle_{k}": v for k, v in self.oracle_metrics.items()
                    if k in ("f1", "precision", "recall", "threshold")})
        return row


def run_one(split: Split, factory: Callable[[], Detector], seed: int = 0,
            calibration: str = "stream", q: float = 0.95, n_cal: int = 100,
            with_oracle: bool = True) -> RunResult:
    """Обучает и оценивает одну модель на одной сущности.

    calibration задаёт, откуда берётся порог:

      "stream" (по умолчанию) — по первым n_cal точкам самого тестового потока.
          Метки при этом НЕ используются: берётся квантиль скоров. Это
          соответствует реальному внедрению, когда систему калибруют на
          известно исправном участке работы оборудования сразу после установки.
          Первые n_cal точек исключаются из оценки, чтобы калибровочный участок
          не входил в тест.

      "crossentity" — по валидационным сегментам (нормальные участки других
          прогонов). Вариант без всякого контакта с целевым потоком; на SKAB
          он не работает, потому что разброс между прогонами больше, чем внутри
          прогона, и порог не переносится. Этот результат приводится в отчёте
          как самостоятельный вывод о переносимости порогов.
    """
    set_seed(seed)
    s = standardize_split(split)
    det = factory()

    t0 = time.perf_counter()
    det.fit(s.train_segments)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    test_scores = np.nan_to_num(det.score(s.test), nan=0.0, posinf=0.0, neginf=0.0)
    score_s = time.perf_counter() - t0

    if calibration == "stream":
        if n_cal >= len(test_scores):
            raise ValueError("калибровочный участок длиннее теста")
        if s.test_label[:n_cal].any():
            raise ValueError(f"{split.name}: в калибровочном участке есть аномалии; "
                             "уменьшите n_cal или исключите эту сущность")
        thr = float(np.quantile(test_scores[:n_cal], q))
        eval_scores, eval_label = test_scores[n_cal:], s.test_label[n_cal:]
    elif calibration == "crossentity":
        val_scores = np.nan_to_num(det.score_segments(s.val_segments),
                                   nan=0.0, posinf=0.0, neginf=0.0)
        thr = select_threshold(val_scores, method="quantile", q=q)
        eval_scores, eval_label = test_scores, s.test_label
    else:
        raise ValueError(f"неизвестный способ калибровки: {calibration}")

    res = evaluate(eval_scores, eval_label, thr)

    oracle: dict = {}
    if with_oracle:
        thr_o = select_threshold(np.empty(0), method="oracle_best_f1",
                                 test_scores=eval_scores, test_label=eval_label)
        oracle = evaluate(eval_scores, eval_label, thr_o).to_dict()

    dataset = split.name.split("/")[0] if "/" in split.name else split.name
    entity = split.name[len(dataset) + 1:] if "/" in split.name else ""
    return RunResult(dataset=dataset, entity=entity, model=det.name, seed=seed,
                     fit_seconds=fit_s, score_seconds=score_s,
                     metrics=res.to_dict(), oracle_metrics=oracle)


def _evaluate_scores(test_scores: np.ndarray, test_label: np.ndarray,
                     val_scores_fn, calibration: str, q: float, n_cal: int,
                     with_oracle: bool, name: str):
    """Общая часть: выбор порога и подсчёт метрик по уже готовым скорам."""
    if calibration == "stream":
        if n_cal >= len(test_scores):
            raise ValueError("калибровочный участок длиннее теста")
        if test_label[:n_cal].any():
            raise ValueError(f"{name}: в калибровочном участке есть аномалии")
        thr = float(np.quantile(test_scores[:n_cal], q))
        eval_scores, eval_label = test_scores[n_cal:], test_label[n_cal:]
    elif calibration == "crossentity":
        val_scores = np.nan_to_num(val_scores_fn(), nan=0.0, posinf=0.0, neginf=0.0)
        thr = select_threshold(val_scores, method="quantile", q=q)
        eval_scores, eval_label = test_scores, test_label
    else:
        raise ValueError(f"неизвестный способ калибровки: {calibration}")

    res = evaluate(eval_scores, eval_label, thr)
    oracle: dict = {}
    if with_oracle:
        thr_o = select_threshold(np.empty(0), method="oracle_best_f1",
                                 test_scores=eval_scores, test_label=eval_label)
        oracle = evaluate(eval_scores, eval_label, thr_o).to_dict()
    return res, oracle


def run_group(splits: list[Split], factory: Callable[[], Detector], seed: int = 0,
              calibration: str = "stream", q: float = 0.95, n_cal: int = 100,
              with_oracle: bool = True) -> list[RunResult]:
    """Прогон модели на наборе сущностей с ОБЩЕЙ обучающей выборкой.

    Модель обучается один раз и затем применяется ко всем сущностям. Это
    корректно, потому что нормировка и обучение зависят только от обучающих
    сегментов, одинаковых внутри группы, и даёт выигрыш на порядок там, где
    сущностей много, а нормальный режим один (TEP: 100 прогонов, одна обучающая
    выборка).

    Вызывающая сторона отвечает за то, чтобы обучающие сегменты действительно
    совпадали; проверка выполняется здесь по идентичности объектов.
    """
    if not splits:
        return []
    first = splits[0]
    if any(s.train_segments is not first.train_segments for s in splits):
        raise ValueError("run_group требует общих обучающих сегментов")

    set_seed(seed)
    sc = Standardizer().fit(first.train)
    train_std = [sc.transform(seg) for seg in first.train_segments]

    det = factory()
    t0 = time.perf_counter()
    det.fit(train_std)
    fit_s = time.perf_counter() - t0

    val_cache: dict = {}

    def val_scores_fn():
        if "v" not in val_cache:
            val_cache["v"] = np.concatenate(
                [det.score(sc.transform(seg)) for seg in first.val_segments])
        return val_cache["v"]

    out: list[RunResult] = []
    for sp in splits:
        t0 = time.perf_counter()
        test_scores = np.nan_to_num(det.score(sc.transform(sp.test)),
                                    nan=0.0, posinf=0.0, neginf=0.0)
        score_s = time.perf_counter() - t0
        res, oracle = _evaluate_scores(test_scores, sp.test_label, val_scores_fn,
                                       calibration, q, n_cal, with_oracle, sp.name)
        dataset = sp.name.split("/")[0] if "/" in sp.name else sp.name
        entity = sp.name[len(dataset) + 1:] if "/" in sp.name else ""
        out.append(RunResult(dataset=dataset, entity=entity, model=det.name, seed=seed,
                             fit_seconds=fit_s / len(splits), score_seconds=score_s,
                             metrics=res.to_dict(), oracle_metrics=oracle))
    return out


def group_by_training(splits: list[Split]) -> list[list[Split]]:
    """Группирует сущности по идентичности обучающих сегментов."""
    groups: dict[int, list[Split]] = {}
    for sp in splits:
        groups.setdefault(id(sp.train_segments), []).append(sp)
    return list(groups.values())
