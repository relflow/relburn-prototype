"""A Number's objective: what it is called, and what it aims at."""

import warnings

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

warnings.filterwarnings("ignore")


def test_the_objective_is_an_option_and_no_type_jitters():
    assert rf.Number().objective == "mae"
    assert rf.Ordinal(objective="huber").objective == "huber"
    with pytest.raises(ValueError, match="mae"):
        rf.Number(objective="l2")
    declared = [
        lambda: rf.Number(jitter=0.1),
        lambda: rf.Duration(source="at", start="2026-01-01", jitter=0.1),
        lambda: rf.Ordinal(jitter=0.1),
        lambda: rf.Period("hour_of_day", jitter=0.1),
        lambda: rf.Vector(size=2, jitter=0.1),
    ]
    for declare in declared:
        with pytest.raises(TypeError, match="jitter"):
            declare()


def skewed(count: int, seed: int) -> pa.Table:
    """A target of mean 1.65 and median 1: lognormal, with nothing to read it from."""
    rng = np.random.default_rng(seed)
    return pa.table({"noise": rng.normal(size=count), "y": rng.lognormal(0.0, 1.0, count)})


@pytest.mark.parametrize(("objective", "aim"), [("mae", 1.0), ("mse", np.exp(0.5))])
def test_mae_aims_at_the_median_and_mse_at_the_mean(objective, aim):
    model = rf.Model(width=16, noise=rf.Number, y=rf.Number(predict=True, objective=objective))
    model.fit(skewed(2048, 0), steps=600, learning_rate=3e-3, seed=1)
    predicted = model.predict(skewed(256, 1).drop_columns(["y"]))["y"].struct["value"].to_numpy()
    assert abs(np.median(predicted) - aim) < 0.15 * aim, (objective, np.median(predicted))
