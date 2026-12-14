"""
prepare_tep.py — конвертация Tennessee Eastman Process из .RData в parquet.

Исходные файлы (Rieth et al., Harvard Dataverse, DOI 10.7910/DVN/6C3JR1,
CC0 Public Domain):
    TEP_FaultFree_Training.RData   500 прогонов нормального режима по 500 точек;
    TEP_Faulty_Testing.RData       20 отказов x 500 прогонов по 960 точек,
                                   отказ вводится с 161-й точки (8 часов).

Полный файл с отказами содержит около 9,6 млн строк по 55 столбцов и в формате
float64 занимает порядка 4 ГБ, что близко к пределу оперативной памяти рабочей
машины. Поэтому сразу после чтения данные прореживаются по числу прогонов и
переводятся в float32: для сравнения моделей 20-50 прогонов на тип отказа
достаточно, а 500 избыточны.

Запуск:
    python scripts/prepare_tep.py --runs-per-fault 20
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "tep"

#: отказ вводится после 8 часов работы при интервале опроса 3 минуты
FAULT_START = 160
#: длина тестового прогона
RUN_LENGTH = 960


def read_rdata(path: Path) -> pd.DataFrame:
    import pyreadr
    print(f"читаю {path.name} ({path.stat().st_size / 1e6:.0f} МБ)...")
    result = pyreadr.read_r(str(path))
    key = next(iter(result))
    df = result[key]
    del result
    gc.collect()
    print(f"  {len(df):,} строк, {len(df.columns)} столбцов")
    return df


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """float64 -> float32 для переменных процесса, целые -> int16/int32."""
    for col in df.columns:
        if col in ("faultNumber", "simulationRun", "sample"):
            df[col] = df[col].astype(np.int32)
        else:
            df[col] = df[col].astype(np.float32)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-per-fault", type=int, default=20,
                    help="сколько прогонов оставить на каждый тип отказа")
    ap.add_argument("--train-runs", type=int, default=40,
                    help="сколько нормальных прогонов оставить для обучения")
    args = ap.parse_args()

    # --- нормальный режим ---------------------------------------------------
    src = DATA / "TEP_FaultFree_Training.RData"
    if not src.exists():
        raise SystemExit(f"не найден {src}; см. scripts/download_data.py --dataset tep")
    df = downcast(read_rdata(src))
    runs = sorted(df["simulationRun"].unique())[:args.train_runs]
    df = df[df["simulationRun"].isin(runs)].reset_index(drop=True)
    out = DATA / "fault_free_training.parquet"
    df.to_parquet(out, index=False)
    print(f"  -> {out.name}: {len(df):,} строк, прогонов {len(runs)}")
    del df
    gc.collect()

    # --- отказы -------------------------------------------------------------
    src = DATA / "TEP_Faulty_Testing.RData"
    if not src.exists():
        raise SystemExit(f"не найден {src}")
    df = read_rdata(src)
    keep = df["simulationRun"] <= args.runs_per_fault
    df = df[keep].reset_index(drop=True)
    gc.collect()
    df = downcast(df)
    out = DATA / "faulty_testing.parquet"
    df.to_parquet(out, index=False)
    print(f"  -> {out.name}: {len(df):,} строк, "
          f"отказов {df['faultNumber'].nunique()}, прогонов на отказ {args.runs_per_fault}")

    # --- проверки -----------------------------------------------------------
    lengths = df.groupby(["faultNumber", "simulationRun"]).size().unique()
    print(f"длины прогонов: {lengths}")
    if not (len(lengths) == 1 and lengths[0] == RUN_LENGTH):
        print("  ВНИМАНИЕ: длина прогона отличается от ожидаемых "
              f"{RUN_LENGTH}; проверьте FAULT_START в loaders.py")
    print(f"типы отказов: {sorted(df['faultNumber'].unique())}")


if __name__ == "__main__":
    main()
