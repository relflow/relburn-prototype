"""Train a repeat-purchase model on fictional records, save it, and score three new customers."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import polars as pl
import relflow as rf


class Order(rf.Branch):
    """One order known at the customer's prediction cutoff."""

    amount = rf.Number
    category = rf.Category
    days_ago = rf.Number


class Customer(rf.Model):
    """A customer history, and whether they buy again within 30 days."""

    days_since_signup = rf.Number
    orders = Order(length=32, overflow="tail")
    returns_in_30d = rf.Boolean(predict=True)


def observations(count: int, *, prefix: str, seed: int) -> pl.DataFrame:
    """Sample fictional future outcomes using only recency known at the cutoff."""
    rng = random.Random(seed)
    records = []
    for ordinal in range(count):
        recent = rng.choice((3, 7, 14, 45, 60, 90))
        days = sorted(rng.sample(range(recent + 1, 181), rng.randrange(1, 8)), reverse=True) + [recent]
        records.append(
            {
                "customer_id": f"{prefix}-{ordinal:04d}",
                "days_since_signup": float(rng.randrange(365, 1096)),
                "orders": [
                    {
                        "amount": round(rng.uniform(10, 150), 2),
                        "category": rng.choice(("books", "home", "sports")),
                        "days_ago": float(day),
                    }
                    for day in days
                ],
                "returns_in_30d": rng.random() < (0.85 if recent <= 14 else 0.15),
            }
        )
    return pl.DataFrame(records)


REQUESTS = pl.DataFrame(
    [
        {
            "customer_id": "recent",
            "days_since_signup": 730.0,
            "orders": [
                {"amount": 80.0, "category": "home", "days_ago": 75.0},
                {"amount": 35.0, "category": "books", "days_ago": 3.0},
            ],
        },
        {
            "customer_id": "less-recent",
            "days_since_signup": 730.0,
            "orders": [
                {"amount": 80.0, "category": "home", "days_ago": 150.0},
                {"amount": 35.0, "category": "books", "days_ago": 90.0},
            ],
        },
        {
            "customer_id": "occasional",
            "days_since_signup": 400.0,
            "orders": [
                {"amount": 45.0, "category": "sports", "days_ago": 14.0},
            ],
        },
    ]
)


def main(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    observations(512, prefix="train", seed=42).write_parquet(output / "train.parquet")
    observations(128, prefix="validation", seed=43).write_parquet(output / "validation.parquet")
    REQUESTS.write_parquet(output / "requests.parquet")

    model = Customer(preset="small")
    model.fit(output / "train.parquet", validate=output / "validation.parquet", learning_rate=1e-3)
    model.save(output / "customer.rf")

    trained = rf.load(output / "customer.rf")
    predictions = trained.predict(output / "requests.parquet", retain=["customer_id"])
    for row in predictions.iter_rows(named=True):
        print(f"{row['customer_id']}: {row['returns_in_30d']['probability']:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("repeat-purchase-run"))
    main(parser.parse_args().output)
