"""Velocity estimates from the public sensor contract at 20 Hz."""

from dataclasses import replace

import numpy as np
import pytest

from liverua.tracking.contracts import PositionSample
from liverua.tracking.velocity import VelocityEstimator


def sample(t, xy, confidence=0.93):
    return PositionSample(t, (*map(float, xy), 0.075), confidence)


@pytest.mark.parametrize("speed", (0.045, 0.08))
def test_visible_velocity_accuracy_with_missing_samples_and_outliers(speed):
    rng = np.random.default_rng(3)
    errors = []
    for heading in np.linspace(0., 2. * np.pi, 12, endpoint=False):
        velocity = speed * np.array([np.cos(heading), np.sin(heading)])
        estimator = VelocityEstimator()
        history = []
        for tick in range(80):
            t = tick * 0.05
            xy = (0.42, -0.26) + t * velocity + rng.normal(0., 0.001, 2)
            if tick % 17 == 9:
                xy += (0.006, -0.004)
            history.append(sample(t, xy, confidence=0.2 if tick % 13 == 6 else 0.93))
            out = estimator.update(history[-11:], t)
            if out.valid:
                errors.append(np.linalg.norm(np.array(out.v_hat[:2]) - velocity))
                assert out.v_hat[2] == 0 and out.n_samples >= 5
                assert 0 <= out.residual_m < 0.012 and out.uncertainty_m_s >= 0
    p90 = np.percentile(errors, 90)
    print(f"{speed:.3f} m/s visible velocity error p90 {p90:.6f} m/s, n={len(errors)}")
    assert len(errors) > 750
    assert p90 <= 0.025


def test_resets_after_a_jump_and_rewarms_from_the_new_motion_only():
    estimator = VelocityEstimator()
    history = [sample(i * 0.05, (i * 0.004, 0)) for i in range(10)]
    assert estimator.update(history, 0.45).valid
    history.append(sample(0.50, (0.08, 0)))
    reset = estimator.update(history, 0.50)
    assert reset.status == "residual_jump" and not reset.confidence and reset.v_hat == (0., 0., 0.)
    for i in range(1, 5):
        t = 0.50 + i * 0.05
        history.append(sample(t, (0.08 + i * 0.004, 0)))
        out = estimator.update(history, t)
        assert out.status == ("warmup" if i < 4 else "ok")
    assert out.n_samples == 5 and out.v_hat == pytest.approx((0.08, 0., 0.))
    assert estimator.update(history, 0.80).age_s == pytest.approx(0.10)
    assert estimator.update(history, 0.80001).status == "stale"


def test_repeated_reversals_clear_direction_and_confidence():
    estimator = VelocityEstimator()
    history = []
    xy = 0.
    for i in range(38):
        xy += (1 if i // 9 % 2 == 0 else -1) * 0.003
        history.append(sample(i * 0.05, (xy, 0.)))
        result = estimator.update(history[-11:], i * 0.05)
        if i in (10, 19, 28, 37):
            assert result.status == "reversal" and result.v_hat == (0., 0., 0.) and result.confidence == 0.
        if i in (6, 15, 24, 33):
            assert result.valid and result.v_hat[0] == pytest.approx(0.06 if i // 9 % 2 == 0 else -0.06)


def test_invalid_and_future_observations_do_not_seed_a_fit():
    estimator = VelocityEstimator()
    points = [sample(i * 0.05, (i * 0.004, 0.)) for i in range(5)]
    points = [replace(point, confidence=0.) for point in points[:4]] + points[4:]
    latest = points[-1]
    invalid = [replace(latest, sim_time_s=0.19, p_world=(np.nan, 0., 0.)),
               replace(latest, sim_time_s=0.19, confidence=np.nan),
               replace(latest, sim_time_s=0.50)]
    result = estimator.update(points + invalid, 0.25)
    assert result.status == "warmup" and result.n_samples == 1
    assert result.p_latest == latest.p_world and result.age_s == pytest.approx(0.05)
