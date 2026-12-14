"""
make_tables.py — сводные таблицы и статистические выводы по результатам прогонов.

Запуск:  python -m src.make_tables --dataset skab smd tep

Для каждого датасета печатает и сохраняет:
  * сводку по методам (среднее ± СКО по seed'ам);
  * критерий Фридмана и средние ранги с критической разностью Немени;
  * критерий Уилкоксона каждого метода против лучшего тривиального baseline;
  * сравнение честного F1 и F1 под point-adjust.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .eval.stats import critical_difference_table, friedman_nemenyi, pivot_metric, wilcoxon_pairs

RESULTS = Path(__file__).resolve().parents[1] / "results"

MAIN = ["pr_auc", "roc_auc", "precision", "recall", "f1", "range_f1", "aff_f1",
        "event_recall", "mean_delay", "n_false_alarms", "f1_point_adjust", "oracle_f1"]


def summary_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Среднее и СКО по seed'ам (усреднение сначала внутри seed по сущностям)."""
    cols = [c for c in MAIN if c in raw.columns]
    per_seed = raw.groupby(["model", "seed"])[cols].mean().reset_index()
    out = per_seed.groupby("model")[cols].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.sort_values("pr_auc_mean", ascending=False)


def point_adjust_inflation(raw: pd.DataFrame) -> pd.DataFrame:
    """Во сколько раз point-adjust завышает F1 для каждого метода."""
    g = raw.groupby("model")[["f1", "f1_point_adjust"]].mean()
    g["inflation"] = g["f1_point_adjust"] / g["f1"].replace(0, float("nan"))
    return g.sort_values("inflation", ascending=False).round(3)


def analyse(dataset: str, metric: str = "pr_auc") -> None:
    path = RESULTS / f"raw_{dataset}.csv"
    if not path.exists():
        print(f"[{dataset}] нет файла {path.name}, пропускаю")
        return
    raw = pd.read_csv(path)
    print("=" * 78)
    print(f"ДАТАСЕТ: {dataset.upper()}   сущностей: {raw.entity.nunique()}, "
          f"методов: {raw.model.nunique()}, seed'ов: {raw.seed.nunique()}")
    print("=" * 78)

    summ = summary_table(raw)
    summ.to_csv(RESULTS / f"summary_{dataset}.csv")
    show = [f"{m}_mean" for m in ["pr_auc", "f1", "range_f1", "aff_f1",
                                  "event_recall", "mean_delay", "f1_point_adjust"]]
    print("\n-- сводка (среднее по seed'ам)")
    print(summ[[c for c in show if c in summ.columns]].round(3).to_string())

    print("\n-- завышение F1 протоколом point-adjust")
    print(point_adjust_inflation(raw).to_string())

    table = pivot_metric(raw, metric)
    if table.shape[0] >= 3 and table.shape[1] >= 2:
        res = friedman_nemenyi(table)
        print(f"\n-- критерий Фридмана по {metric}: "
              f"χ² = {res.statistic:.1f}, p = {res.p_value:.2e}, "
              f"{'различия значимы' if res.significant else 'различия не значимы'}")
        print(f"   критическая разность Немени (α = 0,05): {res.critical_difference:.2f}")
        cd = critical_difference_table(res)
        cd.to_csv(RESULTS / f"ranks_{dataset}.csv", index=False)
        print(cd.to_string(index=False))

        best_trivial = max([m for m in table.columns
                            if m in ("Random", "L2", "1-NN", "PCA", "Persistence")],
                           key=lambda m: table[m].mean(), default=None)
        if best_trivial:
            print(f"\n-- критерий Уилкоксона против лучшего тривиального метода "
                  f"({best_trivial}), поправка Холма")
            w = wilcoxon_pairs(table, baseline=best_trivial)
            w.to_csv(RESULTS / f"wilcoxon_{dataset}.csv", index=False)
            print(w.round(4).to_string(index=False))
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["skab", "smd", "tep"])
    ap.add_argument("--metric", default="pr_auc")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    for d in args.dataset:
        analyse(d, args.metric)


if __name__ == "__main__":
    main()
