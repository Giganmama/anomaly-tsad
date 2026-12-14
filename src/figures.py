"""
figures.py — построение рисунков для отчёта.

Оформление подчинено требованиям к тексту работы: шрифт Times New Roman,
десятичная запятая, подписи по-русски, достаточный для печати размер шрифта.
Рисунки сохраняются в figures/ в PNG с разрешением 200 dpi.

Запуск:  python -m src.figures --dataset skab smd tep
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from .eval.stats import friedman_nemenyi, pivot_metric  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})

#: запятая вместо точки в десятичных дробях — требование к оформлению
COMMA = FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ","))


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  сохранено: {path.name}")
    return path


def fig_metric_bars(raw: pd.DataFrame, dataset: str, metric: str = "pr_auc") -> None:
    """Столбчатая диаграмма метрики по методам с усами СКО по seed'ам."""
    per_seed = raw.groupby(["model", "seed"])[metric].mean().reset_index()
    agg = per_seed.groupby("model")[metric].agg(["mean", "std"]).sort_values("mean")

    fig, ax = plt.subplots(figsize=(7, 0.45 * len(agg) + 1.5))
    colors = ["#b0b0b0" if m == "Random" else "#3a6ea5" for m in agg.index]
    ax.barh(agg.index, agg["mean"], xerr=agg["std"].fillna(0), color=colors,
            error_kw={"ecolor": "#404040", "capsize": 3})
    ax.set_xlabel({"pr_auc": "PR-AUC", "f1": "F1", "range_f1": "Range F1"}.get(metric, metric))
    ax.set_title(f"{dataset.upper()}: {metric} по методам (среднее ± СКО по seed)")
    ax.xaxis.set_major_formatter(COMMA)
    _save(fig, f"{dataset}_{metric}_bars")


def fig_point_adjust(raw: pd.DataFrame, dataset: str) -> None:
    """Честный F1 против F1 под протоколом point-adjust."""
    g = raw.groupby("model")[["f1", "f1_point_adjust"]].mean().sort_values("f1")
    y = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(g) + 1.5))
    ax.barh(y - 0.2, g["f1"], height=0.4, label="F1 (честный)", color="#3a6ea5")
    ax.barh(y + 0.2, g["f1_point_adjust"], height=0.4,
            label="F1 с point-adjust", color="#c25b56")
    ax.set_yticks(y, g.index)
    ax.set_xlabel("F1")
    ax.set_title(f"{dataset.upper()}: завышение качества протоколом point-adjust")
    ax.xaxis.set_major_formatter(COMMA)
    ax.set_xlim(0, max(1.0, float(g["f1_point_adjust"].max()) * 1.05))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False)
    _save(fig, f"{dataset}_point_adjust")


def fig_critical_difference(raw: pd.DataFrame, dataset: str, metric: str = "pr_auc") -> None:
    """Диаграмма критических различий: средние ранги и интервал Немени."""
    table = pivot_metric(raw, metric)
    if table.shape[0] < 3 or table.shape[1] < 2:
        return
    res = friedman_nemenyi(table)
    ranks = res.mean_ranks
    fig, ax = plt.subplots(figsize=(7, 0.4 * len(ranks) + 1.8))
    y = np.arange(len(ranks))
    ax.errorbar(ranks.to_numpy(), y, xerr=res.critical_difference / 2,
                fmt="o", color="#3a6ea5", ecolor="#8aa8c4", capsize=4)
    ax.set_yticks(y, ranks.index)
    ax.invert_yaxis()
    ax.set_xlabel("средний ранг (1 — лучший)")
    ax.set_title(f"{dataset.upper()}: критические различия по {metric}\n"
                 f"критерий Фридмана p = {res.p_value:.1e}, "
                 f"CD = {res.critical_difference:.2f}".replace(".", ","))
    _save(fig, f"{dataset}_critical_difference")


def fig_delay_vs_quality(raw: pd.DataFrame, dataset: str) -> None:
    """Компромисс «задержка обнаружения — качество»."""
    g = raw.groupby("model")[["mean_delay", "pr_auc"]].mean().dropna()
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(g["mean_delay"], g["pr_auc"], s=60, color="#3a6ea5")
    for name, row in g.iterrows():
        ax.annotate(name, (row["mean_delay"], row["pr_auc"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xlabel("средняя задержка обнаружения, точек")
    ax.set_ylabel("PR-AUC")
    ax.set_title(f"{dataset.upper()}: задержка обнаружения и качество")
    ax.yaxis.set_major_formatter(COMMA)
    _save(fig, f"{dataset}_delay_vs_quality")


def build(dataset: str) -> None:
    path = RESULTS / f"raw_{dataset}.csv"
    if not path.exists():
        print(f"[{dataset}] нет {path.name}, пропускаю")
        return
    print(f"[{dataset}] строю рисунки")
    raw = pd.read_csv(path)
    fig_metric_bars(raw, dataset, "pr_auc")
    fig_point_adjust(raw, dataset)
    fig_critical_difference(raw, dataset)
    fig_delay_vs_quality(raw, dataset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["skab", "smd", "tep"])
    args = ap.parse_args()
    for d in args.dataset:
        build(d)


if __name__ == "__main__":
    main()
