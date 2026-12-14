"""
loaders.py — загрузка бенчмарков в единый формат Split.

Каждый датасет приводится к списку «сущностей» (entity): отдельный прогон стенда,
отдельная машина или отдельный технологический процесс. Для каждой сущности есть
обучающая часть (только нормальный режим) и тестовая часть с поточечной разметкой.

Поддерживаются:
  SKAB — водяной циркуляционный стенд Сколтеха, 8 датчиков, 1 Гц;
  SMD  — Server Machine Dataset (OmniAnomaly), 28 машин, 38 метрик;
  TEP  — Tennessee Eastman Process (Rieth et al.), 52 переменные, 20 типов отказов.

Данные в репозиторий не кладутся: см. scripts/download_data.py.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from ..eval.protocol import Split, chronological_split

DATA_ROOT = Path(__file__).resolve().parents[2] / "data"

SKAB_COLUMNS = [
    "Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
    "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS",
]


# ---------------------------------------------------------------------------
# SKAB
# ---------------------------------------------------------------------------
def _skab_entities(root: Path, groups: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Читает размеченные файлы SKAB.

    Возвращает {имя: (данные, метки, длина нормального участка в начале)}.
    """
    out: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
    for group in groups:
        gdir = root / group
        if not gdir.exists():
            continue
        for csv in sorted(gdir.glob("*.csv"),
                          key=lambda p: int(p.stem) if p.stem.isdigit() else -1):
            df = pd.read_csv(csv, sep=";", index_col="datetime", parse_dates=True)
            x = df[SKAB_COLUMNS].to_numpy(dtype=np.float64)
            y = np.nan_to_num(df["anomaly"].to_numpy(dtype=np.float64), nan=0.0).astype(int)
            first = np.flatnonzero(y == 1)
            n_normal = int(first[0]) if first.size else len(x)
            out[f"{group}/{csv.stem}"] = (x, y, n_normal)
    return out


def load_skab(root: Path | None = None, val_files: int = 5,
              groups: tuple[str, ...] = ("valve1", "valve2", "other"),
              exclude: tuple[str, ...] = (),
              protocol: Literal["kfold", "loo", "anomaly_free"] = "kfold",
              n_folds: int = 5,
              min_normal: int = 150) -> list[Split]:
    """Загружает SKAB.

    protocol="kfold" (по умолчанию) — блочная кросс-валидация по файлам. Файлы
    делятся на n_folds блоков; для каждого блока обучающая выборка собирается из
    нормальных начальных участков файлов ОСТАЛЬНЫХ блоков. Внутри блока
    обучающая выборка общая, поэтому модель обучается один раз на блок, а не
    один раз на файл (см. runner.run_group): для нейросетевых моделей это
    сокращает время прогона примерно в семь раз при том же объёме обучающих
    данных.

    protocol="loo" — leave-one-file-out: для каждого файла своя обучающая
    выборка из всех остальных файлов. Данных на обучение чуть больше, но модель
    переобучается для каждого файла. Оставлен для проверки, что выбор между
    kfold и loo на результаты не влияет.

    В обоих вариантах нормальные точки тестового файла отстоят от обучающего
    распределения в среднем на 0,75 СКО, то есть распределения согласованы.

    protocol="anomaly_free" — наивный вариант: обучение на файле anomaly-free.csv.
    Он записан в другой конфигурации стенда (расход 125 против 32 л/мин,
    виброускорение 0,21 против 0,026 g), поэтому нормальные точки тестовых файлов
    отстоят от обучающего распределения в среднем на 24 СКО. В этом режиме любая
    модель помечает аномалией весь тест. Вариант сохранён намеренно: он
    используется в отчёте для количественной демонстрации того, как сдвиг
    распределения между сеансами записи разрушает обнаружение аномалий.

    val_files — сколько файлов из обучающего пула отводится под валидацию
    (выбор порога). Валидация делается на уровне файлов, а не точек, чтобы
    фрагменты одного прогона не попадали одновременно в обучение и валидацию.
    min_normal — минимальная длина нормального участка; более короткие файлы
    в обучающий пул не попадают.
    """
    root = Path(root) if root else DATA_ROOT / "skab_repo" / "data"
    if not root.exists():
        raise FileNotFoundError(f"не найден {root}; запустите scripts/download_data.py")

    entities = _skab_entities(root, groups)
    if not entities:
        raise RuntimeError(f"в {root} не найдено размеченных файлов SKAB")
    names = [n for n in entities if n not in exclude]

    if protocol == "anomaly_free":
        free_path = root / "anomaly-free" / "anomaly-free.csv"
        train_pool = pd.read_csv(free_path, sep=";", index_col="datetime",
                                 parse_dates=True)[SKAB_COLUMNS].to_numpy(dtype=np.float64)
        n_val = max(1, int(round(len(train_pool) * 0.2)))
        return [Split(train_segments=[train_pool[:-n_val]],
                      val_segments=[train_pool[-n_val:]],
                      test=entities[n][0], test_label=entities[n][1],
                      name=f"SKAB/{n}") for n in names]

    if protocol == "kfold":
        return _skab_kfold(entities, names, n_folds, val_files, min_normal)

    if protocol != "loo":
        raise ValueError(f"неизвестный протокол SKAB: {protocol}")

    splits: list[Split] = []
    for target in names:
        donors = [n for n in names
                  if n != target and entities[n][2] >= min_normal]
        if len(donors) <= val_files:
            raise RuntimeError(f"слишком мало файлов-доноров для {target}")
        # валидационные файлы выбираются детерминированно, с равномерным шагом
        step = len(donors) / val_files
        val_idx = {int(i * step) for i in range(val_files)}
        val_names = [d for i, d in enumerate(donors) if i in val_idx]
        tr_names = [d for i, d in enumerate(donors) if i not in val_idx]

        splits.append(Split(
            train_segments=[entities[d][0][:entities[d][2]] for d in tr_names],
            val_segments=[entities[d][0][:entities[d][2]] for d in val_names],
            test=entities[target][0], test_label=entities[target][1],
            name=f"SKAB/{target}"))
    return splits


def _skab_kfold(entities: dict, names: list[str], n_folds: int,
                val_files: int, min_normal: int) -> list[Split]:
    """Блочная кросс-валидация по файлам.

    Файлы распределяются по блокам по очереди (file i -> блок i mod n_folds),
    поэтому группы valve1/valve2/other равномерно представлены в каждом блоке.
    Обучающие сегменты внутри блока — один и тот же объект, что позволяет
    обучить модель один раз на блок.
    """
    if n_folds < 2:
        raise ValueError("нужно минимум два блока")
    folds = [[n for i, n in enumerate(names) if i % n_folds == f] for f in range(n_folds)]

    splits: list[Split] = []
    for f, test_names in enumerate(folds):
        if not test_names:
            continue
        donors = [n for n in names
                  if n not in test_names and entities[n][2] >= min_normal]
        if len(donors) <= val_files:
            raise RuntimeError(f"блок {f}: слишком мало файлов-доноров")
        step = len(donors) / val_files
        val_idx = {int(i * step) for i in range(val_files)}
        val_names = [d for i, d in enumerate(donors) if i in val_idx]
        tr_names = [d for i, d in enumerate(donors) if i not in val_idx]

        # один и тот же список объектов для всех сущностей блока
        train_segments = [entities[d][0][:entities[d][2]] for d in tr_names]
        val_segments = [entities[d][0][:entities[d][2]] for d in val_names]
        for target in test_names:
            splits.append(Split(train_segments=train_segments,
                                val_segments=val_segments,
                                test=entities[target][0],
                                test_label=entities[target][1],
                                name=f"SKAB/{target}"))
    return splits


# ---------------------------------------------------------------------------
# SMD
# ---------------------------------------------------------------------------
def load_smd(root: Path | None = None, val_fraction: float = 0.2,
             machines: tuple[str, ...] | None = None) -> list[Split]:
    """Загружает Server Machine Dataset.

    Структура каталога: train/<machine>.txt, test/<machine>.txt,
    test_label/<machine>.txt — CSV без заголовка, 38 столбцов.
    """
    root = Path(root) if root else DATA_ROOT / "ServerMachineDataset"
    tr_dir, te_dir, lb_dir = root / "train", root / "test", root / "test_label"
    if not tr_dir.exists():
        raise FileNotFoundError(f"не найден {tr_dir}; запустите scripts/download_data.py")

    splits: list[Split] = []
    for tr_file in sorted(tr_dir.glob("*.txt")):
        machine = tr_file.stem
        if machines and machine not in machines:
            continue
        te_file, lb_file = te_dir / f"{machine}.txt", lb_dir / f"{machine}.txt"
        if not (te_file.exists() and lb_file.exists()):
            continue
        train_full = np.loadtxt(tr_file, delimiter=",", dtype=np.float64)
        test = np.loadtxt(te_file, delimiter=",", dtype=np.float64)
        label = np.loadtxt(lb_file, delimiter=",", dtype=np.float64).astype(int)
        splits.append(chronological_split(train_full, test, label,
                                          val_fraction=val_fraction, name=f"SMD/{machine}"))
    if not splits:
        raise RuntimeError(f"в {root} не найдено машин SMD")
    return splits


# ---------------------------------------------------------------------------
# TEP
# ---------------------------------------------------------------------------
def load_tep(root: Path | None = None, val_fraction: float = 0.2,
             faults: tuple[int, ...] = tuple(range(1, 21)),
             runs_per_fault: int = 5, train_runs: int = 40,
             fault_start: int = 160) -> list[Split]:
    """Загружает Tennessee Eastman Process (версия Rieth et al.).

    Ожидаются паркет-файлы, подготовленные scripts/download_data.py из исходных
    .RData. Тестовый прогон длится 960 точек, отказ вводится с точки fault_start
    (значение по умолчанию соответствует документации датасета).

    runs_per_fault — число тестовых прогонов на каждый тип отказа; train_runs —
    число нормальных прогонов в обучающей выборке. Полный датасет (500 прогонов
    на отказ) для сравнения моделей избыточен.

    Внимание при интерпретации метрик: отказ вводится на 161-й точке и
    сохраняется до конца прогона, поэтому доля аномальных точек составляет 83 %.
    Поточечные F1 и PR-AUC при такой доле почти неинформативны (случайный
    классификатор даёт PR-AUC 0,83); содержательны задержка обнаружения и
    частота ложных тревог на участке до отказа.

    Обучающая выборка едина для всех прогонов: нормальный режим в TEP один.
    """
    root = Path(root) if root else DATA_ROOT / "tep"
    fault_free = root / "fault_free_training.parquet"
    faulty_test = root / "faulty_testing.parquet"
    if not fault_free.exists() or not faulty_test.exists():
        raise FileNotFoundError(f"не найдены паркет-файлы TEP в {root}; "
                                "запустите scripts/download_data.py")

    df_tr = pd.read_parquet(fault_free)
    df_te = pd.read_parquet(faulty_test)
    feat_cols = [c for c in df_tr.columns
                 if c.startswith("xmeas_") or c.startswith("xmv_")]

    # Обучение: нормальные прогоны. Каждый прогон — отдельный сегмент: окна не
    # должны пересекать границу между двумя независимыми запусками симулятора.
    tr_runs = sorted(df_tr["simulationRun"].unique())[:train_runs]
    segments = [df_tr[df_tr["simulationRun"] == r][feat_cols].to_numpy(dtype=np.float64)
                for r in tr_runs]
    n_val = max(1, int(round(len(segments) * val_fraction)))
    train_segments, val_segments = segments[:-n_val], segments[-n_val:]

    splits: list[Split] = []
    for fault in faults:
        sub = df_te[df_te["faultNumber"] == fault]
        for run in sorted(sub["simulationRun"].unique())[:runs_per_fault]:
            test = sub[sub["simulationRun"] == run][feat_cols].to_numpy(dtype=np.float64)
            label = np.zeros(len(test), dtype=int)
            label[fault_start:] = 1
            splits.append(Split(train_segments=train_segments,
                                val_segments=val_segments,
                                test=test, test_label=label,
                                name=f"TEP/f{fault:02d}_r{run}"))
    if not splits:
        raise RuntimeError("не удалось собрать прогоны TEP")
    return splits


# ---------------------------------------------------------------------------
# Единая точка входа
# ---------------------------------------------------------------------------
LOADERS = {"skab": load_skab, "smd": load_smd, "tep": load_tep}


def load_dataset(name: str, **kwargs) -> list[Split]:
    key = name.lower()
    if key not in LOADERS:
        raise ValueError(f"неизвестный датасет {name}; доступны {sorted(LOADERS)}")
    return LOADERS[key](**kwargs)


def describe(splits: list[Split]) -> pd.DataFrame:
    """Сводная таблица по сущностям: размеры, доля аномалий, число событий."""
    from ..eval.metrics import ranges
    rows = []
    for s in splits:
        r = ranges(s.test_label)
        rows.append({
            "entity": s.name,
            "n_features": s.n_features,
            "n_train": len(s.train),
            "n_val": len(s.val),
            "n_test": len(s.test),
            "anomaly_rate": float(s.test_label.mean()),
            "n_events": len(r),
            "mean_event_len": float(np.mean([e - b + 1 for b, e in r])) if r else 0.0,
        })
    return pd.DataFrame(rows)
