"""Тесты внесения дефектов."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.inject import (FAULT_KINDS, add_missing, add_noise, inject_fault,
                             random_fault)


@pytest.fixture
def series() -> np.ndarray:
    rng = np.random.default_rng(0)
    n = 400
    t = np.arange(n)
    x = np.column_stack([
        np.sin(t / 20.0) * 5.0 + rng.normal(0, 0.1, n),   # канал с большой шкалой
        rng.normal(0, 0.01, n),                            # канал с малой шкалой
        np.full(n, 7.0),                                   # константный канал
    ])
    return x


# --- стресс-тесты -----------------------------------------------------------

def test_noise_zero_is_identity(series):
    rng = np.random.default_rng(1)
    assert np.array_equal(add_noise(series, 0.0, rng), series)


def test_noise_negative_rejected(series):
    with pytest.raises(ValueError):
        add_noise(series, -0.1, np.random.default_rng(1))


def test_noise_scales_per_channel(series):
    """Шум задан в долях СКО канала, поэтому относительная добавка одинакова."""
    rng = np.random.default_rng(2)
    out = add_noise(series, 0.2, rng)
    added = out - series
    for j in (0, 1):
        assert added[:, j].std() == pytest.approx(0.2 * series[:, j].std(), rel=0.2)


def test_noise_leaves_constant_channel(series):
    out = add_noise(series, 0.5, np.random.default_rng(3))
    assert np.array_equal(out[:, 2], series[:, 2])


def test_noise_does_not_mutate_input(series):
    before = series.copy()
    add_noise(series, 0.3, np.random.default_rng(4))
    assert np.array_equal(series, before)


def test_missing_zero_rate(series):
    out, lost = add_missing(series, 0.0, np.random.default_rng(5))
    assert np.array_equal(out, series)
    assert not lost.any()


def test_missing_rate_out_of_range(series):
    with pytest.raises(ValueError):
        add_missing(series, 1.5, np.random.default_rng(5))


def test_missing_marks_roughly_the_requested_share(series):
    _, lost = add_missing(series, 0.3, np.random.default_rng(6))
    assert lost.mean() == pytest.approx(0.3, abs=0.05)


def test_missing_ffill_leaves_no_nan(series):
    out, lost = add_missing(series, 0.4, np.random.default_rng(7))
    assert lost.any()
    assert np.isfinite(out).all()


def test_missing_ffill_copies_previous_value():
    x = np.arange(10, dtype=float).reshape(-1, 1)

    class Fixed:
        """Теряем ровно точку с индексом 3."""

        def random(self, shape):
            r = np.ones(shape)
            r[3, 0] = 0.0
            return r

    out, lost = add_missing(x, 0.5, Fixed())
    assert lost[3, 0] and lost.sum() == 1
    assert out[3, 0] == x[2, 0]        # подставлено предыдущее
    assert out[4, 0] == x[4, 0]        # остальное не тронуто


def test_missing_ffill_handles_lost_head():
    """Если потеряно первое значение, берётся первое известное, а не NaN."""
    x = np.arange(10, dtype=float).reshape(-1, 1)

    class Fixed:
        def random(self, shape):
            r = np.ones(shape)
            r[0, 0] = 0.0
            return r

    out, _ = add_missing(x, 0.5, Fixed())
    assert np.isfinite(out).all()
    assert out[0, 0] == x[1, 0]


def test_missing_nan_mode_keeps_nan(series):
    out, lost = add_missing(series, 0.2, np.random.default_rng(8), fill="nan")
    assert np.isnan(out[lost]).all()


# --- сбои датчика -----------------------------------------------------------

@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_fault_touches_only_target_channel(series, kind):
    inj = inject_fault(series, kind, start=100, length=30, channel=0,
                       rng=np.random.default_rng(9))
    for j in (1, 2):
        assert np.array_equal(inj.x[:, j], series[:, j])


@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_fault_does_not_mutate_input(series, kind):
    before = series.copy()
    inject_fault(series, kind, start=100, length=30, channel=0,
                 rng=np.random.default_rng(10))
    assert np.array_equal(series, before)


@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_fault_leaves_outside_untouched(series, kind):
    inj = inject_fault(series, kind, start=100, length=30, channel=0,
                       rng=np.random.default_rng(11))
    outside = ~inj.mask
    assert np.array_equal(inj.x[outside, 0], series[outside, 0])


def test_stuck_holds_previous_value(series):
    inj = inject_fault(series, "stuck", start=100, length=30, channel=0,
                       rng=np.random.default_rng(12))
    held = inj.x[100:130, 0]
    assert np.all(held == series[99, 0])   # ровно одно и то же значение


def test_dropout_matches_stuck(series):
    """Выпадение и залипание дают одинаковый ряд — в этом и суть пары."""
    a = inject_fault(series, "stuck", start=100, length=30, channel=0,
                     rng=np.random.default_rng(13))
    b = inject_fault(series, "dropout", start=100, length=30, channel=0,
                     rng=np.random.default_rng(13))
    assert np.array_equal(a.x, b.x)


def test_drift_is_monotone_ramp(series):
    inj = inject_fault(series, "drift", start=100, length=50, channel=0,
                       rng=np.random.default_rng(14), magnitude=3.0)
    added = inj.x[100:150, 0] - series[100:150, 0]
    assert np.all(np.diff(added) > 0)
    assert added[0] == pytest.approx(0.0)
    assert added[-1] == pytest.approx(3.0 * series[:, 0].std())


def test_spike_changes_exactly_one_point(series):
    inj = inject_fault(series, "spike", start=100, length=99, channel=0,
                       rng=np.random.default_rng(15), magnitude=4.0)
    assert inj.length == 1 and inj.mask.sum() == 1
    changed = np.flatnonzero(inj.x[:, 0] != series[:, 0])
    assert changed.tolist() == [100]
    assert abs(inj.x[100, 0] - series[100, 0]) == pytest.approx(
        4.0 * series[:, 0].std())


def test_fault_on_constant_channel_is_visible(series):
    """У константного канала нет СКО — дефект всё равно должен быть заметен."""
    inj = inject_fault(series, "drift", start=100, length=30, channel=2,
                       rng=np.random.default_rng(16), magnitude=3.0)
    assert not np.array_equal(inj.x[:, 2], series[:, 2])


def test_fault_rejects_bad_arguments(series):
    rng = np.random.default_rng(17)
    with pytest.raises(ValueError):
        inject_fault(series, "stuck", start=0, length=10, channel=0, rng=rng)
    with pytest.raises(ValueError):
        inject_fault(series, "stuck", start=390, length=50, channel=0, rng=rng)
    with pytest.raises(ValueError):
        inject_fault(series, "stuck", start=10, length=10, channel=9, rng=rng)
    with pytest.raises(ValueError):
        inject_fault(series, "неведомый", start=10, length=10, channel=0, rng=rng)


def test_mask_marks_the_injected_span(series):
    inj = inject_fault(series, "drift", start=120, length=40, channel=1,
                       rng=np.random.default_rng(18))
    assert inj.mask.sum() == 40
    assert inj.start == 120 and inj.end == 160
    assert inj.mask[120] and inj.mask[159] and not inj.mask[160]


# --- случайное размещение ---------------------------------------------------

@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_random_fault_stays_in_normal_part(series, kind):
    inj = random_fault(series, kind, np.random.default_rng(19),
                       normal_until=200, length=30)
    assert inj.end <= 200 - 10
    assert inj.start >= 1


def test_random_fault_refuses_when_no_room(series):
    with pytest.raises(ValueError):
        random_fault(series, "drift", np.random.default_rng(20),
                     normal_until=20, length=50)


def test_random_fault_is_reproducible(series):
    a = random_fault(series, "stuck", np.random.default_rng(21), normal_until=300)
    b = random_fault(series, "stuck", np.random.default_rng(21), normal_until=300)
    assert (a.start, a.channel) == (b.start, b.channel)
    assert np.array_equal(a.x, b.x)
