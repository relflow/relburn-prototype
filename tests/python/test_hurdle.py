"""``hurdle=``: values that a number piles up at, told apart from the rest of them."""

import numpy as np
import pyarrow as pa
import pytest
import relflow as rf

BANDS = ("none", "tens", "scores", "more")


def orders(count: int, seed: int) -> pa.Table:
    """Orders whose refund is nothing as often as not, the likelier the lower their `risk`, and else grows with
    their `price`. `band` is the refund in the words of `BANDS`, and `share` how much of the price came back: none
    of it, all of it, or a part."""
    rng = np.random.default_rng(seed)
    risk, price = rng.random(count), rng.normal(size=count)
    back = rng.random(count) < risk
    refund = np.where(back, np.exp(2.5 + 0.8 * price + 0.2 * rng.normal(size=count)), 0.0)
    band = np.array(BANDS)[np.digitize(refund, [1e-9, 20.0, 100.0])]
    share = np.where(back, np.where(price > 0, 1.0, np.round(rng.uniform(0.2, 0.8, count), 3)), 0.0)
    return pa.table(
        {"risk": risk, "price": price, "refund": refund, "rank": np.ceil(refund / 10), "band": band, "share": share}
    )


def answered(name: str, target: rf.Leaf) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, float]]:
    """What a small model of one target predicts of held-out orders, the truth, and what a pass measures of it."""
    kind = pa.int64() if isinstance(target, rf.Ordinal) and target.values is None else None
    table, held = (orders(count, seed).select(["risk", "price", name]) for count, seed in ((4096, 0), (2048, 1)))
    if kind is not None:
        table, held = (part.set_column(2, name, part[name].cast(kind)) for part in (table, held))
    model = rf.Model(width=24, risk=rf.Number(), price=rf.Number(), **{name: target})
    model.fit(table, steps=500, batch_size=128, learning_rate=3e-3, seed=0)
    found = model.predict(held.drop_columns([name]))[name].struct.unnest()
    written = {column.name: column.to_numpy() for column in found}
    measured = {key.split("/validate.")[-1]: value for key, value in model.validate(held).items()}
    return written, held[name].to_numpy(), measured


def test_a_number_is_at_its_hurdle_where_that_is_likelier_than_not():
    written, truth, measured = answered("refund", rf.Number(predict=True, hurdle=0))
    value, cleared = written["value"], written["cleared"]
    assert ((value == 0) == (cleared <= 0.5)).all()
    assert 0.3 < (value == 0).mean() < 0.7
    # `cleared` is a chance: of the orders given about 0.7 to have a refund, about 0.7 have one.
    for low, high in ((0.0, 0.3), (0.3, 0.7), (0.7, 1.0)):
        among = (cleared >= low) & (cleared < high)
        assert abs((truth[among] > 0).mean() - cleared[among].mean()) < 0.1, (low, high)
    # A pass measures what is written.
    assert measured["mae.content"] == pytest.approx(np.abs(value - truth).mean(), rel=1e-4)
    assert measured["accuracy.hurdle"] == pytest.approx(((cleared > 0.5) == (truth > 0)).mean(), abs=1e-6)


def test_several_values_are_told_apart():
    written, truth, _ = answered("share", rf.Number(predict=True, hurdle=(0, 1)))
    value, cleared = written["value"], written["cleared"]
    sides = [np.isin(side, (0.0, 1.0)) for side in (value, truth)]
    assert all(0.4 < side.mean() < 0.98 for side in sides)
    assert (cleared[sides[0]] <= 0.5).all()
    right = {pile: (truth[value == pile] == pile).mean() for pile in (0.0, 1.0)}
    assert min(right.values()) > 0.6, right


def test_a_rank_that_clears_its_hurdle_is_another_rank():
    for name, target, pile in (
        ("rank", rf.Ordinal(predict=True, hurdle=0), 0),
        ("band", rf.Ordinal(values=BANDS, predict=True, hurdle="none"), "none"),
    ):
        written, truth, measured = answered(name, target)
        assert ((written["value"] == pile) == (written["cleared"] <= 0.5)).all(), name
        assert set(written["value"]) <= set(truth), name
        right = ((written["value"] == pile) == (truth == pile)).mean()
        assert measured["accuracy.hurdle"] == pytest.approx(right, abs=1e-6) and right > 0.7, name


def test_a_mean_lies_between_a_hurdle_and_the_rest():
    written, truth, _ = answered("refund", rf.Number(predict=True, hurdle=0, objective="mse"))
    assert (written["value"] != 0).all() and (written["cleared"] < 0.4).any()
    assert abs(written["value"].mean() - truth.mean()) < 0.15 * truth.mean()


def test_a_hurdle_is_a_state_of_its_own():
    """A profile counts its values there, and the others spread as if there were no such values."""
    rows = orders(4000, 0)
    model = rf.Model(
        width=16,
        price=rf.Number(),
        refund=rf.Number(predict=True, hurdle=0),
        share=rf.Number(predict=True, hurdle=(0, 1)),
        band=rf.Ordinal(values=BANDS, predict=True, hurdle="none"),
    )
    profile = model.profile(rows)
    states = {row["field"]: row for row in profile.table().to_dicts()}
    refund, share = rows["refund"].to_numpy(), rows["share"].to_numpy()
    paid = refund[refund > 0]
    for field, at in (("/refund", refund == 0), ("/share", np.isin(share, (0, 1))), ("/band", refund == 0)):
        assert (states[field]["hurdle"], states[field]["valued"]) == (at.sum(), (~at).sum()), field
        assert profile.learned(field)["raw"]["count"] == (~at).sum(), field
    assert states["/price"]["hurdle"] == 0
    raw, log = (profile.learned("/refund")[lane] for lane in ("raw", "log"))
    assert (raw["mean"], raw["std"]) == pytest.approx((paid.mean(), paid.std()))
    assert log["mean"] == pytest.approx(np.log1p(paid).mean())
    # Twice as many orders without a refund move the state, and no refund.
    more = model.profile(pa.concat_tables([rows, rows.filter(refund == 0)]))
    found = {(row["field"], row["part"]): row for row in more.drift(profile).to_dicts()}
    assert found["/refund", "states"]["score"] > 0.05 and found["/refund", "values"]["score"] == 0
    measures = {measure["name"]: measure["value"] for measure in found["/refund", "states"]["measures"]}
    before, after = len(refund) - len(paid), 2 * (len(refund) - len(paid))
    assert measures["hurdle"] == pytest.approx(after / (after + len(paid)) - before / len(refund))


def test_what_a_hurdle_can_name():
    assert rf.Number(hurdle=0).hurdle == 0 and rf.Number(hurdle=(0, 1)).hurdle == (0, 1)
    assert rf.Number().hurdle is None and rf.Ordinal(values=BANDS, hurdle="none").hurdle == "none"
    for declare, said in (
        (lambda: rf.Number(hurdle=[]), "must name a value, or several"),
        (lambda: rf.Number(hurdle=(0, 1, 0.0)), "must name each value once"),
        (lambda: rf.Number(hurdle=float("nan")), "finite"),
        (lambda: rf.Ordinal(hurdle=0.5), "must name ranks"),
        (lambda: rf.Ordinal(values=BANDS, hurdle="nothing"), "none of the declared values: none, tens, scores, more"),
    ):
        with pytest.raises(ValueError, match=said):
            declare()
    with pytest.raises(TypeError, match='hurdle: invalid type: string "none"'):
        rf.Number(hurdle="none")
    with pytest.raises(TypeError, match="hurdle"):
        rf.Duration(source="at", start="2026-01-01", hurdle=0)
