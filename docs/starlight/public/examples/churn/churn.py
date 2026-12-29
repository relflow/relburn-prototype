"""Train on a small churn fixture and score two customers."""

import json
from pathlib import Path

import polars as pl
import relflow as rf


class MonthlyUsage(rf.Branch):
    """Monthly observations from a subscriber's usage history."""

    month = rf.Period("month_of_year")
    minutes = rf.Number


class ChurnModel(rf.Model):
    """Predict cancellation from the subscriber's plan and usage history."""

    plan = rf.Category
    monthly_usage = MonthlyUsage(length=12, overflow="tail")
    churn_90d = rf.Boolean(predict=True)


fixture = json.loads(Path(__file__).with_name("customers.json").read_text(encoding="utf-8"))

model = ChurnModel(preset="small")
model.fit(pl.DataFrame(fixture["train"]), validate=pl.DataFrame(fixture["validation"]))

predictions = model.predict(pl.DataFrame(fixture["requests"]), retain=["customer_id"])
for row in predictions.iter_rows(named=True):
    print(f"{row['customer_id']}: {row['churn_90d']['probability']:.3f}")
