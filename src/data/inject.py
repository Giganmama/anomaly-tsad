"""Внесение искусственных дефектов во временные ряды.

Модуль решает две разные задачи, и их важно не смешивать.

1. СТРЕСС-ТЕСТЫ (`add_noise`, `add_missing`). Портится весь ряд целиком, разметка
   аномалий не меняется. Вопрос: насколько падает качество детектора, когда
   данные зашумлены или часть значений потеряна. Это проверка устойчивости.

2. СБОИ ДАТЧИКА (`inject_fault`). В НОРМАЛЬНЫЙ участок ряда вносится дефект
   одного канала — неисправность измерительного тракта, а не технологического
   процесса. Вопрос: пометит ли детектор этот участок аномалией. Пометит почти
   наверняка, и в этом проблема: на производстве такие ложные тревоги подрывают
   доверие к системе, потому что чинить нужно датчик, а не оборудование.
   Отличить одно от другого — задача ВКР; здесь ставится пилотный эксперимент,
   показывающий, что сами по себе детекторы этого не умеют.

Все функции не меняют вход и принимают `numpy.random.Generator`, поэтому
результат воспроизводим при фиксированном seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

FaultKind = Literal["stuck", "drift", "spike", "dropout"]
FAULT_KINDS: tuple[FaultKind, ...] = ("stuck", "drift", "spike", "dropout")


@dataclass
class Injection:
    """Результат внесения дефекта.

    x       — копия ряда с дефектом, форма (n, d);
    mask    — булев вектор длины n: True там, где дефект присутствует;
    kind    — тип дефекта;
    channel — номер испорченного канала;
    start   — индекс начала;
    length  — длительность в точках.
    """

    x: np.ndarray
    mask: np.ndarray
    kind: str
    channel: int
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


# ---------------------------------------------------------------------------
# Стресс-тесты: порча всего ряда
# ---------------------------------------------------------------------------

def add_noise(x: np.ndarray, sigma_ratio: float,
              rng: np.random.Generator) -> np.ndarray:
    """Аддитивный гауссов шум с СКО, пропорциональным разбросу канала.

    sigma_ratio = 0,1 означает шум с СКО в 10 % от собственного СКО канала.
    Масштабирование поканальное: иначе шум одной амплитуды для давления в барах
    и для виброускорения в g означал бы совершенно разную степень порчи.

    Каналы с нулевым разбросом (константы) остаются нетронутыми.
    """
    if sigma_ratio < 0:
        raise ValueError("sigma_ratio должен быть неотрицательным")
    if sigma_ratio == 0:
        return x.copy()
    scale = x.std(axis=0)
    scale[scale == 0] = 0.0
    return x + rng.normal(0.0, 1.0, size=x.shape) * (scale * sigma_ratio)


def add_missing(x: np.ndarray, rate: float, rng: np.random.Generator,
                fill: Literal["ffill", "nan"] = "ffill") -> tuple[np.ndarray, np.ndarray]:
    """Случайная потеря значений с последующим восстановлением.

    Возвращает (испорченный ряд, маска потерянных значений той же формы).

    fill="ffill" — потерянные значения заменяются последним известным
    (так поступает подавляющее большинство реальных конвейеров сбора данных,
    поэтому это и есть честная модель потерь). Если потеряно самое первое
    значение канала, подставляется первое известное: «предыдущего» ещё нет.

    fill="nan" — значения остаются NaN; вариант для проверки того, как метод
    ведёт себя с явными пропусками.
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError("rate должен лежать в [0, 1]")
    out = x.copy()
    lost = rng.random(x.shape) < rate
    if not lost.any():
        return out, lost
    out[lost] = np.nan
    if fill == "nan":
        return out, lost

    for j in range(out.shape[1]):
        col = out[:, j]
        known = ~np.isnan(col)
        if not known.any():          # потерян весь канал — восстанавливать нечего
            col[:] = 0.0
            continue
        idx = np.where(known, np.arange(len(col)), 0)
        np.maximum.accumulate(idx, out=idx)
        col[:] = col[idx]
        first = int(np.argmax(known))
        col[:first] = col[first]     # голова ряда: «вперёд» вместо «назад»
    return out, lost


# ---------------------------------------------------------------------------
# Сбои датчика: порча одного канала на ограниченном участке
# ---------------------------------------------------------------------------

def inject_fault(x: np.ndarray, kind: FaultKind, start: int, length: int,
                 channel: int, rng: np.random.Generator,
                 magnitude: float = 3.0) -> Injection:
    """Внести в канал `channel` дефект типа `kind` начиная с точки `start`.

    magnitude задаётся в единицах СКО канала, поэтому одно и то же значение
    означает одинаковую выраженность дефекта на любых данных.

    Типы дефектов:

    stuck   — залипание: датчик перестаёт обновляться и повторяет последнее
              значение. Самый частый отказ в промышленной телеметрии и самый
              коварный: ряд выглядит «спокойным», и пороговые правила молчат.
    drift   — дрейф нуля: к показаниям добавляется линейно растущая добавка,
              от нуля до magnitude·СКО. Типично для старения и загрязнения
              датчика; развивается медленно и похоже на настоящий уход процесса.
    spike   — одиночный выброс: ровно одна точка смещается на magnitude·СКО.
              Помеха в линии связи или сбой АЦП. Длительность всегда 1.
    dropout — выпадение: значения теряются и заполняются последним известным.
              От залипания отличается тем, что потеря произошла в канале связи,
              а не в самом датчике; по виду ряда эти два случая не различаются,
              что и делает пару интересной для ВКР.
    """
    if kind not in FAULT_KINDS:
        raise ValueError(f"неизвестный тип дефекта: {kind}")
    n, d = x.shape
    if not 0 <= channel < d:
        raise ValueError(f"канал {channel} вне диапазона [0, {d})")
    if length < 1:
        raise ValueError("длительность должна быть положительной")
    if kind == "spike":
        length = 1
    if start < 1 or start + length > n:
        raise ValueError(
            f"участок [{start}, {start + length}) не умещается в ряд длины {n} "
            "(для stuck и dropout нужна хотя бы одна точка слева)")

    out = x.copy()
    mask = np.zeros(n, dtype=bool)
    mask[start:start + length] = True
    sl = slice(start, start + length)
    sigma = float(x[:, channel].std())
    if sigma == 0.0:
        sigma = 1.0                       # константный канал: шкалы нет

    if kind in ("stuck", "dropout"):
        out[sl, channel] = x[start - 1, channel]
    elif kind == "drift":
        ramp = np.linspace(0.0, magnitude * sigma, length)
        out[sl, channel] = x[sl, channel] + ramp
    elif kind == "spike":
        sign = 1.0 if rng.random() < 0.5 else -1.0
        out[start, channel] = x[start, channel] + sign * magnitude * sigma

    return Injection(x=out, mask=mask, kind=kind, channel=channel,
                     start=start, length=length)


def random_fault(x: np.ndarray, kind: FaultKind, rng: np.random.Generator,
                 normal_until: int, length: int = 50,
                 magnitude: float = 3.0, margin: int = 10) -> Injection:
    """Внести дефект в случайное место НОРМАЛЬНОГО начала ряда.

    normal_until — индекс первой аномальной точки: дефект целиком помещается
    левее, иначе он смешается с настоящей аномалией и эксперимент потеряет
    смысл. margin — отступ от границы, чтобы последствия дефекта (например,
    конец дрейфа) не прилегали к ней вплотную.

    Канал выбирается случайно. Бросает исключение, если нормального участка
    не хватает: молча укорачивать дефект нельзя, иначе разные сущности получат
    несопоставимые условия.
    """
    if kind == "spike":
        length = 1
    lo, hi = 1, normal_until - length - margin
    if hi <= lo:
        raise ValueError(
            f"нормального участка ({normal_until} точек) не хватает для дефекта "
            f"длиной {length} с отступом {margin}")
    start = int(rng.integers(lo, hi + 1))
    channel = int(rng.integers(0, x.shape[1]))
    return inject_fault(x, kind, start=start, length=length, channel=channel,
                        rng=rng, magnitude=magnitude)
