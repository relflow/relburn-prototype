"""A shop's customers: data, and a model of them with processors of its own.

Saved models import the processors they name from here, as they would from a user's package.
"""

import numpy as np
import polars as pl
import pyarrow as pa
import relflow as rf


class Order(rf.Branch):
    amount = rf.Number
    channel = rf.Category
    heading = rf.Vector(size=2)
    late = rf.Boolean(predict=True)


class Customer(rf.Model):
    age = rf.Number
    plan = rf.Category
    home = rf.Coordinates(source=("latitude", "longitude"))
    note = rf.Text
    orders = Order(length=6)
    churn = rf.Boolean(predict=True)
    spend = rf.Number(predict=True)
    going = rf.Vector(size=2, predict=True)

    @rf.preprocess
    def ages(frame, year: int = 2026):
        return frame.with_columns(age=year - pl.col("born"))


@rf.postprocess
def verdict(frame, above: float = 0.5):
    return frame.with_columns(leaves=pl.col("churn").struct.field("probability") > above)


def customers(count, seed=0):
    """Customers leave if few of their orders came by web, and head to the right of where they did last. A heading
    is the two coordinates of a direction."""
    random = np.random.default_rng(seed)

    def order():
        channel, turn = str(random.choice(["web", "shop"])), float(random.uniform(0, 2 * np.pi))
        heading = [float(np.sin(turn)), float(np.cos(turn))]
        return {
            "amount": float(random.uniform(1, 50)),
            "channel": channel,
            "heading": heading,
            "late": channel == "shop",
        }

    def right(heading):
        return [heading[1], -heading[0]]

    rows = []
    for at in range(count):
        orders = [order() for _ in range(random.integers(0, 6))]
        rows.append(
            {
                "customer_id": at,
                "born": int(random.integers(1940, 2005)),
                "plan": str(random.choice(["free", "pro"])) if random.random() > 0.05 else None,
                "latitude": float(random.uniform(40, 60)),
                "longitude": float(random.uniform(-10, 10)),
                "note": " ".join(random.choice(["late", "kind", "rude", "ok"], random.integers(0, 4))),
                "orders": orders,
                "churn": sum(order["channel"] == "web" for order in orders) < 2,
                "spend": sum(order["amount"] for order in orders),
                "going": right(orders[-1]["heading"]) if orders else None,
            }
        )
    return pa.Table.from_pylist(rows)
