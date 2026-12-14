"""
bench.py — замеры пригодности моделей к работе в потоке.

Для потоковой системы (раздел ВКР) важна не только точность. Модель пригодна,
если успевает обработать очередное окно быстрее, чем приходит следующее
наблюдение, и помещается в память узла обработки.

Измеряются:
  * latency_ms  — время обработки ОДНОГО окна, медиана и 95-й процентиль;
                  процентиль важнее среднего: редкие долгие вызовы и создают
                  переполнение очереди;
  * throughput  — число окон в секунду при пакетной обработке;
  * fit_seconds — время обучения (сколько занимает переобучение модели);
  * peak_mb     — пиковый прирост памяти процесса при инференсе.

Замер идёт после «прогрева»: первые вызовы включают компиляцию ядер CUDA и
аллокацию буферов и не отражают установившийся режим.
"""
from __future__ import annotations

import gc
import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

from ..eval.protocol import Split, Standardizer
from ..models.base import Detector


@dataclass
class StreamBench:
    model: str
    n_features: int
    window: int
    fit_seconds: float
    latency_median_ms: float
    latency_p95_ms: float
    throughput_windows_per_s: float
    peak_mb: float
    uses_gpu: bool

    def to_dict(self) -> dict:
        return asdict(self)


def benchmark(split: Split, factory: Callable[[], Detector], window: int,
              n_probe: int = 200, warmup: int = 20, seed: int = 0) -> StreamBench:
    """Замеряет задержку и пропускную способность одной модели.

    n_probe — сколько одиночных окон прогоняется для оценки задержки.
    Одиночное окно, а не батч: в потоке наблюдения приходят по одному.
    """
    from ..eval.protocol import set_seed
    set_seed(seed)

    sc = Standardizer().fit(split.train)
    train_std = [sc.transform(seg) for seg in split.train_segments]
    test_std = sc.transform(split.test)

    det = factory()
    t0 = time.perf_counter()
    det.fit(train_std)
    fit_seconds = time.perf_counter() - t0

    if len(test_std) < window + warmup + n_probe:
        n_probe = max(1, len(test_std) - window - warmup)

    # прогрев
    for i in range(warmup):
        det.score(test_std[i:i + window])

    latencies = []
    for i in range(warmup, warmup + n_probe):
        chunk = test_std[i:i + window]
        t0 = time.perf_counter()
        det.score(chunk)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    latencies_arr = np.asarray(latencies)

    # пропускная способность при пакетной обработке всего теста
    t0 = time.perf_counter()
    det.score(test_std)
    batch_seconds = time.perf_counter() - t0
    n_windows = max(1, len(test_std) - window + 1)

    gc.collect()
    tracemalloc.start()
    det.score(test_std)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return StreamBench(
        model=det.name, n_features=split.n_features, window=window,
        fit_seconds=fit_seconds,
        latency_median_ms=float(np.median(latencies_arr)),
        latency_p95_ms=float(np.percentile(latencies_arr, 95)),
        throughput_windows_per_s=float(n_windows / batch_seconds),
        peak_mb=peak / 1e6, uses_gpu=bool(getattr(det, "uses_gpu", False)))


def required_rate(n_sensors: int, hz: float) -> float:
    """Сколько окон в секунду должна обрабатывать система.

    При опросе n_sensors датчиков с частотой hz и шаге окна в одно наблюдение
    поток порождает hz окон в секунду независимо от числа датчиков: вектор
    наблюдений приходит целиком. Функция нужна, чтобы в отчёте сопоставлять
    измеренную пропускную способность с требуемой.
    """
    return float(hz)
