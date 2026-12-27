# %% [markdown]
# ---
# evidence-id: P116
# title: &question Do Coordinates know that the earth is round?
# description: Predict places next to the date line as Coordinates and as pairs of numbers, and read places from
#   anywhere.
# evidence-group: Representation
# evidence-readout:
# - label: "Next to the line, as Coordinates"
#   metric: &places [checks, kilometers off as Coordinates, value]
#   format: number
# - label: "Next to the line, as a pair"
#   metric: &pairs [checks, kilometers off as a pair of numbers, value]
#   format: number
# evidence-review:
#   question: *question
#   modeling: Two clues say how far north and east a place is from a point on the date line, up to some 200 km, and the
#     model predicts the place. One predicts it as Coordinates, and one as a Vector of the same latitude and longitude.
#     A third model reads places from anywhere on earth as Coordinates, and predicts how far they are from a point
#     beside the line.
#   note: Longitudes jump from 180 to -180 at the date line, where places are next to each other all the same.
#   comparison:
#     kind: Controlled comparison
#     metric: Distance between predicted and true places
#     definition: The mean distance over the ground in kilometers, for new places within a kilometer of the date line.
#     direction: Lower is better
#     conditions:
#     - {label: As Coordinates, path: *places, format: number}
#     - {label: As a pair of numbers, path: *pairs, format: number}
# ---
#
# ## Example
#
# ```yaml
# north: 0.4
# east: 0.04
# place: [20.4, -179.92]
# ```
#
# ## Comparison
#
# A pair of numbers has to answer with a jump where the ground has none. What it says next to the line can land anywhere
# between the two ends, on the other side of the world.

# %%
# /// script
# [tool.relflow.evidence]
# capability = "representation"
# types = ["Coordinates", "Vector"]
# conditions = ["unseen-inputs", "representations", "numeric-extremes"]
# ///

import numpy as np
import polars as pl
import relflow as rf


def kilometers(first, second):
    """The distance over the ground between places, given as rows of latitude and longitude."""
    (north, east), (other, west) = np.deg2rad(first).T, np.deg2rad(second).T
    half = np.sin((north - other) / 2) ** 2 + np.cos(north) * np.cos(other) * np.sin((east - west) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(np.clip(half, 0, 1)))


def anywhere(count, rng):
    place = np.stack([rng.uniform(-75, 75, count), rng.uniform(-180, 180, count)], axis=1)
    return pl.DataFrame({"place": place, "distance": kilometers(place, np.array([[25.0, 179.75]])) / 1000})


def around(count, rng, east=1.0):
    """Places up to `east` times two degrees on either side of the line."""
    north, east = rng.uniform(-1, 1, count), rng.uniform(-east, east, count)
    place = np.stack([20 + north, (2 * east + 360) % 360 - 180], axis=1)
    return pl.DataFrame({"north": north, "east": east, "place": place})


def evidence(seed=11601):
    rng = np.random.default_rng(seed)
    train, near = around(8192, rng), around(2048, rng, east=0.005)

    def off(place):
        model = rf.Model(width=64, heads=2, north=rf.Number, east=rf.Number, place=place)
        model.fit(train, epochs=20, learning_rate=0.002, seed=seed)
        said = np.stack(model.predict(near)["place"].struct["value"].to_list())
        return kilometers(np.clip(said, [-90, -180], [90, 180]), near["place"].to_numpy()).mean()

    yield "kilometers off as Coordinates", off(rf.Coordinates(predict=True)), "<", 5
    yield "kilometers off as a pair of numbers", off(rf.Vector(size=2, predict=True)), ">", 30

    train, test = anywhere(8192, rng), anywhere(2048, rng)
    model = rf.Model(width=64, heads=2, place=rf.Coordinates, distance=rf.Number(predict=True))
    model.fit(train, epochs=20, learning_rate=0.002, seed=seed)
    said = model.predict(test)["distance"].struct["value"]
    explained = 1 - ((said - test["distance"]) ** 2).mean() / test["distance"].var()
    yield "variance of the distance explained from Coordinates", explained, ">", 0.94
