"""Jacobian descent: relflow's way of weighing each target's gradient so that no step works against one.
The Gramian and the UPGrad weights are compared with relflow's and torchjd's in the Rust tests; these
check how training uses them."""

import warnings

import numpy as np
import pyarrow as pa
import relflow as rf

warnings.filterwarnings("ignore")


def rows(count, seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, count)
    return pa.table({"x": x, "y": 2 * x + 0.1, "z": np.sin(3 * x)})


class One(rf.Model):
    x = rf.Number
    y = rf.Number(predict=True)


class Two(rf.Model):
    x = rf.Number
    y = rf.Number(predict=True)
    z = rf.Number(predict=True)


def fitted(kind, jacobian, steps=30):
    model = kind(preset="small")
    model.fit(rows(512, 1), steps=steps, batch_size=64, learning_rate=0.003, seed=4, jacobian=jacobian)
    return model


def errors(model):
    table = rows(256, 2)
    said = model.predict(table.drop_columns(["y", "z"]))
    return {
        name: float(np.sqrt(np.mean((said[name].struct["value"].to_numpy() - table[name].to_numpy()) ** 2)))
        for name in said.columns
    }


def test_with_one_target_jacobian_descent_is_plain_descent():
    # relflow adds nothing to a single loss, so the steps are the same.
    plain, weighed = fitted(One, False).weights(), fitted(One, True).weights()
    assert plain.keys() == weighed.keys()
    assert all(np.array_equal(plain[name], weighed[name]) for name in plain)


def test_with_two_targets_both_learn_and_the_steps_differ():
    untrained, plain, weighed = fitted(Two, False, steps=0), fitted(Two, False), fitted(Two, True)
    before, after = errors(untrained), errors(weighed)
    assert all(after[name] < 0.8 * before[name] for name in before), (before, after)
    changed = plain.weights(), weighed.weights()
    assert any(not np.array_equal(changed[0][name], changed[1][name]) for name in changed[0])


def test_with_one_target_jacobian_descent_on_two_devices_is_plain_descent():
    def trained(jacobian):
        model = One(preset="small")
        model.fit(rows(512, 1), steps=12, batch_size=32, learning_rate=0.003, seed=4, devices=2, jacobian=jacobian)
        return model.weights()

    plain, weighed = trained(False), trained(True)
    assert all(np.array_equal(plain[name], weighed[name]) for name in plain)


def test_with_devices_or_accumulation_both_targets_learn_and_a_seed_repeats_the_weights():
    # relflow's devices agree on one weighting per step; accumulated batches are each weighed on their own.
    before = errors(fitted(Two, False, steps=0))
    for options in ({"devices": 2}, {"accumulate": 2}):

        def trained(jacobian, options=options):
            model = Two(preset="small")
            settings = {"steps": 30, "batch_size": 32, "learning_rate": 0.003, "seed": 4}
            model.fit(rows(512, 1), jacobian=jacobian, **settings, **options)
            return model

        first, second, plain = trained(True), trained(True), trained(False)
        after = errors(first)
        assert all(after[name] < 0.8 * before[name] for name in before), (options, before, after)
        weights = first.weights(), second.weights(), plain.weights()
        assert all(np.array_equal(weights[0][name], weights[1][name]) for name in weights[0]), options
        assert any(not np.array_equal(weights[0][name], weights[2][name]) for name in weights[0]), options
