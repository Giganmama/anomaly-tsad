"""
run_experiments.py — полный прогон экспериментов.

Запуск:  python -m src.run_experiments --dataset skab --seeds 3
Результат: results/raw_<dataset>.csv и results/summary_<dataset>.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .data.loaders import describe, load_dataset
from .models.baselines import L2Norm, NearestNeighbor, PCAReconstruction, RandomScore
from .models.classic import IsolationForestDetector, LOFDetector, OCSVMDetector
from .models.forecast import LSTMForecaster, NaivePersistence
from .models.recon import LSTMAutoEncoder, USAD
from .runner import group_by_training, run_group

RESULTS = Path(__file__).resolve().parents[1] / "results"

#: метрики, попадающие в сводную таблицу
SUMMARY_METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1",
                   "range_f1", "aff_f1", "event_recall", "mean_delay",
                   "n_false_alarms", "f1_point_adjust", "oracle_f1",
                   "fit_seconds", "score_seconds"]


def build_models(window: int, seed: int, groups: tuple[str, ...] = ("trivial", "classic", "neural")) -> dict:
    """Фабрики моделей. Гиперпараметры одинаковы для всех датасетов:
    подбор под каждый датасет отдельно был бы скрытой утечкой."""
    models: dict = {}
    if "trivial" in groups:
        models.update(_trivial(window, seed))
    if "classic" in groups:
        models.update(_classic(window, seed))
    if "neural" in groups:
        models.update(_neural(window, seed))
    return models


def _trivial(window: int, seed: int) -> dict:
    return {
        "Random": lambda: RandomScore(window=window, random_state=seed),
        "L2": lambda: L2Norm(window=window),
        "1-NN": lambda: NearestNeighbor(window=window),
        "PCA": lambda: PCAReconstruction(window=window),
        "Persistence": lambda: NaivePersistence(window=window),
    }


def _classic(window: int, seed: int) -> dict:
    return {
        "IForest": lambda: IsolationForestDetector(window=window, random_state=seed),
        "LOF": lambda: LOFDetector(window=window),
        "OC-SVM": lambda: OCSVMDetector(window=window),
    }


def _neural(window: int, seed: int) -> dict:
    return {
        "LSTM-AE": lambda: LSTMAutoEncoder(window=window, random_state=seed),
        "USAD": lambda: USAD(window=window, random_state=seed),
        "LSTM-Pred": lambda: LSTMForecaster(window=window, random_state=seed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="skab")
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--calibration", default="stream", choices=["stream", "crossentity"])
    ap.add_argument("--q", type=float, default=0.95)
    ap.add_argument("--n-cal", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="ограничить число сущностей")
    ap.add_argument("--groups", nargs="+", default=["trivial", "classic", "neural"],
                    choices=["trivial", "classic", "neural"],
                    help="какие группы моделей прогонять")
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    splits = load_dataset(args.dataset)
    if args.limit:
        splits = splits[:args.limit]

    desc = describe(splits)
    desc.to_csv(RESULTS / f"entities_{args.dataset}.csv", index=False)
    print(f"сущностей: {len(splits)}, признаков: {splits[0].n_features}, "
          f"обучающих точек: {len(splits[0].train)}")

    train_groups = group_by_training(splits)
    print(f"групп с общей обучающей выборкой: {len(train_groups)} "
          f"(модель обучается один раз на группу)")

    rows = []
    total = args.seeds * len(build_models(args.window, 0, tuple(args.groups))) * len(splits)
    with tqdm(total=total, desc=args.dataset) as bar:
        for seed in range(args.seeds):
            for name, factory in build_models(args.window, seed, tuple(args.groups)).items():
                for group in train_groups:
                    for res in run_group(group, factory, seed=seed,
                                         calibration=args.calibration,
                                         q=args.q, n_cal=args.n_cal):
                        rows.append(res.flat())
                    bar.update(len(group))

    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / f"raw_{args.dataset}.csv", index=False)

    cols = [c for c in SUMMARY_METRICS if c in raw.columns]
    per_seed = raw.groupby(["model", "seed"])[cols].mean().reset_index()
    summary = per_seed.groupby("model")[cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.sort_values("pr_auc_mean", ascending=False)
    summary.to_csv(RESULTS / f"summary_{args.dataset}.csv")

    meta = {"dataset": args.dataset, "window": args.window, "seeds": args.seeds,
            "groups": list(args.groups),
            "calibration": args.calibration, "q": args.q, "n_cal": args.n_cal,
            "n_entities": len(splits), "n_features": int(splits[0].n_features)}
    (RESULTS / f"meta_{args.dataset}.json").write_text(json.dumps(meta, indent=2,
                                                                  ensure_ascii=False),
                                                       encoding="utf-8")

    pd.set_option("display.width", 220)
    print()
    print(summary[[f"{m}_mean" for m in
                   ["pr_auc", "f1", "range_f1", "aff_f1", "event_recall",
                    "mean_delay", "f1_point_adjust", "oracle_f1"]]].round(3).to_string())


if __name__ == "__main__":
    main()
