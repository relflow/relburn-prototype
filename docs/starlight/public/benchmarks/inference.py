"""Time relflow's predictions on made-up customers: served over HTTP, in batches from a file, and from a cold start.

python inference.py [--device cuda:0] [--json inference.json]

Needs `relflow` alone. Speed does not depend on what a model has learned, so each one trains for a moment only.
"""

import argparse
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import time
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import polars as pl
import relflow as rf

HISTORIES = (10, 100, 1000)
CLIENTS = 32
SECONDS = 5.0


class Order(rf.Branch):
    """One order in a customer's history."""

    amount = rf.Number
    items = rf.Number
    days_ago = rf.Number
    category = rf.Category
    channel = rf.Category
    returned = rf.Boolean


def customer(preset: str, history: int) -> rf.Model:
    """Make a model that reads a customer's last `history` orders."""

    class Customer(rf.Model):
        age = rf.Number
        tenure_days = rf.Number
        plan = rf.Category
        country = rf.Category
        orders = Order(length=history, overflow="tail")
        churn = rf.Boolean(predict=True)

    return Customer(preset=preset)


def customers(count: int, history: int, seed: int = 0) -> pl.DataFrame:
    """Draw customers who each have `history` orders."""
    draw = np.random.default_rng(seed)
    total = count * history
    orders = pl.DataFrame(
        {
            "customer": np.repeat(np.arange(count), history),
            "amount": draw.gamma(2.0, 30.0, total).round(2),
            "items": draw.integers(1, 9, total),
            "days_ago": np.sort(draw.integers(0, 720, (count, history)))[:, ::-1].ravel(),
            "category": draw.choice([f"category-{number}" for number in range(50)], total),
            "channel": draw.choice(["web", "store", "phone"], total),
            "returned": draw.random(total) < 0.1,
        }
    )
    fields = [name for name in orders.columns if name != "customer"]
    lists = orders.group_by("customer", maintain_order=True).agg(pl.struct(fields).alias("orders"))
    return pl.DataFrame(
        {
            "age": draw.integers(18, 80, count),
            "tenure_days": draw.integers(0, 3000, count),
            "plan": draw.choice(["basic", "plus", "pro"], count),
            "country": draw.choice([f"country-{number}" for number in range(30)], count),
            "orders": lists["orders"],
            "churn": draw.random(count) < 0.2,
        }
    )


def milliseconds(seconds: list[float]) -> dict[str, float]:
    """Give the median and the slow end of some durations."""
    return {f"p{at}": round(float(np.percentile(seconds, at)) * 1000, 2) for at in (50, 95, 99)}


def ask(port: int, bodies: list[bytes], seconds: float) -> list[float]:
    """Send one request after another for a while, over one connection, and time each."""
    connection, times, ends = HTTPConnection("127.0.0.1", port), [], time.perf_counter() + seconds
    while (began := time.perf_counter()) < ends:
        connection.request("POST", "/predict", bodies[len(times) % len(bodies)], {"Content-Type": "application/json"})
        response = connection.getresponse()
        answer = response.read()
        if response.status != 200:
            raise RuntimeError(f"{response.status}: {answer[:200]!r}")
        times.append(time.perf_counter() - began)
    return times


def served(path: Path, rows: pl.DataFrame) -> dict:
    """Time JSON requests of one customer each, from one client and from many."""
    bodies = [json.dumps(row).encode() for row in rows.drop("churn").to_dicts()]
    with rf.load(path).serve(port=0) as server:
        port = int(server.url.rsplit(":", 1)[1].strip("/"))
        ask(port, bodies, 1.0)
        alone = ask(port, bodies, SECONDS)
        with multiprocessing.get_context("spawn").Pool(CLIENTS) as pool:
            pool.starmap(ask, [(port, bodies, 1.0)] * CLIENTS)
            together = pool.starmap(ask, [(port, bodies[at:] + bodies[:at], SECONDS) for at in range(CLIENTS)])
    return {
        "request_kib": round(float(np.median([len(body) for body in bodies])) / 1024, 1),
        "one_client_ms": milliseconds(alone),
        "clients": CLIENTS,
        "requests_per_second": round(sum(map(len, together)) / SECONDS),
        "clients_ms": milliseconds([each for times in together for each in times]),
    }


def batched(path: Path, folder: str, rows: pl.DataFrame, size: int, device: str) -> dict:
    """Time predictions of a whole Parquet file, written to another: the median of three after a first."""
    model, times, file = rf.load(path), [], Path(folder, "customers.parquet")
    rows.drop("churn").write_parquet(file)
    for _ in range(4):
        into = file.with_name("predictions.parquet")
        into.unlink(missing_ok=True)
        began = time.perf_counter()
        model.predict(str(file), into=str(into), batch_size=size, device=device)
        times.append(time.perf_counter() - began)
    return {
        "rows": len(rows),
        "batch_size": size,
        "first_seconds": round(times[0], 2),
        "rows_per_second": round(len(rows) / np.median(times[1:])),
    }


def cold(path: Path, row: dict) -> float:
    """Time a new Python process that imports relflow, loads the model and predicts one customer on the CPU."""
    code = "import json, sys, relflow as rf; rf.load(sys.argv[1]).predict([json.loads(sys.argv[2])], device='cpu')"
    times = []
    for _ in range(5):
        began = time.perf_counter()
        subprocess.run([sys.executable, "-c", code, str(path), json.dumps(row)], check=True)
        times.append(time.perf_counter() - began)
    return round(float(np.median(times)), 2)


def main() -> None:
    """Time each preset on each length of history."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", action="append", help="also time batches here, such as cuda:0")
    parser.add_argument("--preset", action="append", help="small and medium by default")
    parser.add_argument("--history", action="append", type=int)
    parser.add_argument("--json", type=Path)
    given = parser.parse_args()
    found = {"relflow": rf.__version__, "system": platform.platform(), "cores": os.cpu_count(), "results": []}
    with tempfile.TemporaryDirectory() as folder:
        for preset in given.preset or ("small", "medium"):
            for history in given.history or HISTORIES:
                path = Path(folder, "customer.rf")
                model = customer(preset, history)
                model.fit(customers(256, 10), epochs=1, batch_size=32, device="cpu")  # short lists train fast
                model.save(path)
                rows = customers(1_000_000 // history, history, seed=1)
                few, sample = rows.head(len(rows) // 10), rows.head(200)
                size = min(1024, 100_000 // history)  # long histories at the default 1,024 outgrow a 24 GB card
                result = {
                    "preset": preset,
                    "history": history,
                    "parameters": sum(int(np.prod(np.shape(value))) for value in model.weights().values()),
                    "cold_start_seconds": cold(path, sample.drop("churn").to_dicts()[0]),
                    "served_cpu": served(path, sample),
                    "batch": {
                        "cpu": batched(path, folder, few, size, "cpu"),
                        **{device: batched(path, folder, rows, size, device) for device in given.device or ()},
                    },
                }
                found["results"].append(result)
                print(json.dumps(result), flush=True)
    if given.json:
        given.json.write_text(json.dumps(found, indent=2) + "\n")


if __name__ == "__main__":
    main()
