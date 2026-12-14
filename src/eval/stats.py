"""
stats.py — статистическая проверка различий между методами.

Сравнивать методы по средним значениям метрики недостаточно: разброс по
сущностям велик, и разница в третьем знаке может быть случайной. Поэтому
используется стандартная для машинного обучения схема (Demšar, JMLR 2006):

  1. Критерий Фридмана — есть ли вообще различия между методами. Непараметрический,
     работает с рангами, не требует нормальности распределения метрики.
  2. Если различия есть — апостериорный тест Немени: методы различаются значимо,
     если их средние ранги отличаются больше, чем на критическую разность CD.
  3. Для пары методов — критерий Уилкоксона для связанных выборок.

Единицей наблюдения служит сущность (прогон стенда, машина), а не отдельная точка:
точки внутри одного прогона зависимы, и усреднение по ним завысило бы значимость.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

#: критические значения теста Немени для уровня значимости 0,05
#: (q_alpha для k методов, распределение стьюдентизированного размаха / sqrt(2))
_NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
    9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391,
}


@dataclass
class FriedmanResult:
    statistic: float
    p_value: float
    n_methods: int
    n_entities: int
    mean_ranks: pd.Series
    critical_difference: float

    @property
    def significant(self) -> bool:
        return bool(np.isfinite(self.p_value) and self.p_value < 0.05)


def pivot_metric(raw: pd.DataFrame, metric: str, average_seeds: bool = True) -> pd.DataFrame:
    """Таблица «сущность × метод» для заданной метрики.

    Если seed'ов несколько, значения по ним усредняются: разные seed одной и той
    же модели на одной сущности — это не независимые наблюдения.
    """
    if metric not in raw.columns:
        raise KeyError(f"нет столбца {metric}; доступны: {sorted(raw.columns)}")
    df = raw.copy()
    keys = ["entity", "model"]
    if average_seeds:
        df = df.groupby(keys, as_index=False)[metric].mean()
    table = df.pivot(index="entity", columns="model", values=metric)
    return table.dropna(axis=0, how="any")


def friedman_nemenyi(table: pd.DataFrame, higher_is_better: bool = True) -> FriedmanResult:
    """Критерий Фридмана и критическая разность Немени.

    table — сущности по строкам, методы по столбцам.
    """
    if table.shape[1] < 2:
        raise ValueError("нужно минимум два метода")
    if table.shape[0] < 3:
        raise ValueError("нужно минимум три сущности")

    values = table.to_numpy(dtype=float)
    if np.allclose(values, values[:, :1]):
        # все методы дали одинаковый результат: критерий Фридмана в этом случае
        # делит на ноль и возвращает NaN. NaN нельзя трактовать как «различий
        # нет» молча, поэтому задаём p = 1 явно.
        stat, p = 0.0, 1.0
    else:
        stat, p = stats.friedmanchisquare(*values.T)
        if not np.isfinite(p):
            stat, p = 0.0, 1.0

    # ранг 1 — лучший метод
    ranks = pd.DataFrame(
        np.apply_along_axis(lambda row: stats.rankdata(-row if higher_is_better else row),
                            axis=1, arr=values),
        index=table.index, columns=table.columns)
    mean_ranks = ranks.mean(axis=0).sort_values()

    k, n = table.shape[1], table.shape[0]
    q = _NEMENYI_Q05.get(k)
    if q is None:
        raise ValueError(f"нет табличного значения Немени для k={k} методов")
    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))

    return FriedmanResult(statistic=float(stat), p_value=float(p), n_methods=k,
                          n_entities=n, mean_ranks=mean_ranks,
                          critical_difference=float(cd))


def wilcoxon_pairs(table: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Критерий Уилкоксона: каждый метод против опорного.

    Возвращает p-значения и медиану разности. Поправка Холма на множественные
    сравнения применяется, поскольку сравнений несколько.
    """
    if baseline not in table.columns:
        raise KeyError(f"нет метода {baseline}")
    rows = []
    for col in table.columns:
        if col == baseline:
            continue
        diff = table[col] - table[baseline]
        if np.allclose(diff, 0):
            p, s = 1.0, 0.0
        else:
            s, p = stats.wilcoxon(table[col], table[baseline], zero_method="zsplit")
        rows.append({"model": col, "baseline": baseline,
                     "median_diff": float(np.median(diff)),
                     "statistic": float(s), "p_raw": float(p)})
    out = pd.DataFrame(rows).sort_values("p_raw").reset_index(drop=True)
    # поправка Холма
    m = len(out)
    adj, running = [], 0.0
    for i, p in enumerate(out["p_raw"]):
        running = max(running, min(1.0, p * (m - i)))
        adj.append(running)
    out["p_holm"] = adj
    out["significant_0.05"] = out["p_holm"] < 0.05
    return out


def critical_difference_table(result: FriedmanResult) -> pd.DataFrame:
    """Группы методов, неразличимых по тесту Немени.

    Два метода статистически неразличимы, если разность их средних рангов
    меньше критической разности.
    """
    names = list(result.mean_ranks.index)
    ranks = result.mean_ranks.to_numpy()
    rows = []
    for i, a in enumerate(names):
        ties = [names[j] for j in range(len(names))
                if j != i and abs(ranks[j] - ranks[i]) < result.critical_difference]
        rows.append({"model": a, "mean_rank": round(float(ranks[i]), 3),
                     "not_distinguishable_from": ", ".join(ties) if ties else "—"})
    return pd.DataFrame(rows)
