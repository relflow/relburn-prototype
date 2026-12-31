"""Whether a wheel of relflow works where this runs.

    python check.py [DEVICE] [ROWS] [EXTRA ...]        DEVICE is auto, cpu or cuda:0

It trains a small model with every common kind of field, predicts, saves, loads and predicts again, and holds a card's
predictions against the CPU's, also of customers without any orders. It says each part as it ends, and its last line is
"RESULT " and JSON: where it ran, how far it came, and how long each part took. It needs nothing but the
wheel. GitHub runs it on the wheels for macOS and Windows (.github/workflows/wheels.yml).

Extras, for a card:

    speed    rows a second at three sizes of work, of which the largest takes a T4 most of an hour
    memory   a batch that few cards train at once, which fit has to split
    two      each step shared by two cards, against one card alone
    starve   more than the card has room for, which has to be a MemoryError, and a fit after it
    threads  predictions from threads that live for one each, and what they leave on the card
    torch    PyTorch computing on the card first, in the same process
"""

import datetime
import json
import logging
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

CHANNELS, PLANS = ["web", "store", "phone"], ["basic", "plus", "pro"]
WORDS = ["late", "parcel", "broken", "lid", "lovely", "colour", "quick", "refund", "wrong", "size", "soft", "fabric"]


class Report:
    """What is known so far, with the seconds of every part."""

    def __init__(self, device):
        system = Path("/etc/os-release")
        named = (
            dict(line.split("=", 1) for line in system.read_text().split("\n") if "=" in line)
            if system.exists()
            else {}
        )
        self.found = {
            "ok": False,
            "at": "start",
            "asked": device,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "libc": "-".join(platform.libc_ver()),
            "system": named.get("PRETTY_NAME", platform.platform()).strip('"'),
            "card": smi("name,driver_version,memory.total,compute_cap"),
            "seconds": {},
        }
        self.clock = time.perf_counter()

    def begin(self, part):
        self.found["at"], self.clock = part, time.perf_counter()

    def end(self, **found):
        self.found["seconds"][self.found["at"]] = took = round(time.perf_counter() - self.clock, 2)
        print(f"{self.found['at']}: {took} s {found or ''}", flush=True)
        self.found |= found


def smi(query):
    """What nvidia-smi says of the first card, or None without one."""
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        said = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30).stdout
        return said.split("\n")[0] or None
    except (OSError, subprocess.SubprocessError):
        return None


def customers(draw, count):
    """Made-up customers with a list of orders, some values missing."""
    import pyarrow as pa

    def order():
        channel = str(draw.choice(CHANNELS))
        return {"amount": float(draw.gamma(2.0, 30.0)), "channel": channel, "returned": bool(draw.random() < 0.1)}

    rows = []
    for _ in range(count):
        plan, orders = str(draw.choice(PLANS)), [order() for _ in range(int(draw.integers(0, 6)))]
        rows.append(
            {
                "age": float(draw.integers(18, 80)) if draw.random() > 0.05 else None,
                "plan": plan,
                "tags": [
                    str(tag) for tag in draw.choice(["vip", "new", "eu"], int(draw.integers(0, 3)), replace=False)
                ],
                "note": " ".join(draw.choice(WORDS, int(draw.integers(0, 8)))),
                "joined": datetime.datetime(2024, 1, 1) + datetime.timedelta(days=int(draw.integers(0, 700))),
                "orders": orders,
                "spend": sum(order["amount"] for order in orders),
                "churn": bool(draw.random() < 0.15 + 0.2 * (plan == "basic") + 0.1 * (not orders)),
            }
        )
    return pa.Table.from_pylist(rows)


def buyers(count, length):
    """Many rows at once, each with about `length` orders."""
    import numpy as np
    import pyarrow as pa

    draw = np.random.default_rng(1)
    sizes = draw.integers(length // 2, length + length // 2 + 1, count)
    ends = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
    total = int(ends[-1])
    orders = [
        pa.array(draw.gamma(2.0, 30.0, total)),
        pa.array(np.array(CHANNELS)[draw.integers(0, 3, total)]),
        pa.array(draw.random(total) < 0.1),
    ]
    orders = pa.StructArray.from_arrays(orders, ["amount", "channel", "returned"])
    return pa.table(
        {
            "age": draw.integers(18, 80, count).astype(float),
            "plan": np.array(PLANS)[draw.integers(0, 3, count)],
            "orders": pa.ListArray.from_arrays(pa.array(ends), orders),
            "churn": pa.array(draw.random(count) < 0.3),
        }
    )


def small(rf):
    """A model with every common kind of field."""

    class Order(rf.Branch):
        amount = rf.Number
        channel = rf.Category
        returned = rf.Boolean(predict=True)

    class Customer(rf.Model):
        age = rf.Number
        plan = rf.Category
        tags = rf.Set
        note = rf.Text
        joined = rf.Period(parts=["month_of_year", "day_of_week"])
        orders = Order(length=32)
        spend = rf.Number(predict=True)
        churn = rf.Boolean(predict=True)

    return Customer(preset="small")


def wide(rf, length, width):
    """A model for `buyers`, as large as the work should be."""

    class Order(rf.Branch):
        amount = rf.Number
        channel = rf.Category
        returned = rf.Boolean

    class Buyer(rf.Model):
        age = rf.Number
        plan = rf.Category
        orders = Order(length=length)
        churn = rf.Boolean(predict=True)

    shape = rf.presets.Shape(layers=2, heads=8, expand=4)
    branch = rf.presets.Shape(layers=2, heads=8, expand=4, outputs=2)
    return Buyer(preset=rf.Preset(width=width, root=shape, branch=branch))


def pace(rows, model):
    """Rows a second in the best epoch after the first, which compiles."""
    return round(len(rows) / min(epoch["seconds"] for epoch in model.history[1:]))


def basics(report, rf, device, count):
    """Fit, predict, save, load, predict again, and predict on the CPU."""
    import numpy as np

    def churn(model, on):
        return np.array([row["churn"]["probability"] for row in model.predict(asked, device=on).to_dicts()])

    draw = np.random.default_rng(0)
    train, valid, asked = customers(draw, count), customers(draw, 400), customers(draw, 300)
    model = small(rf)
    report.begin("fit")
    model.fit(train, validate=valid, epochs=3, device=device)
    report.end(loss=model.history[-1]["loss"])
    report.begin("predict")
    first = churn(model, device)
    report.end()
    report.begin("save and load")
    path = Path(tempfile.mkdtemp()) / "churn.rf"
    model.save(path)
    again = churn(type(model).load(path), device)
    report.end(loaded_apart=float(abs(first - again).max()))
    report.begin("against the cpu")
    report.end(cpu_apart=float(abs(first - churn(model, "cpu")).max()))
    report.begin("customers without anything")
    report.end(bare_apart=max(apart(model, device, few) for few in (bare(asked, 3), bare(asked, 1), asked.slice(0, 1))))
    assert np.isfinite(first).all() and first.std() > 0, "the predictions say nothing"
    assert report.found["loaded_apart"] < 1e-3
    assert report.found["cpu_apart"] < 1e-2 and report.found["bare_apart"] < 1e-2
    return model, asked


def bare(rows, count):
    """The first of some customers, without orders, tags and notes: a batch in which whole lists hold nothing."""
    import pyarrow as pa

    kept = [row | {"orders": [], "tags": [], "note": ""} for row in rows.slice(0, count).to_pylist()]
    return pa.Table.from_pylist(kept, schema=rows.schema)


def apart(model, device, rows):
    """How far what a model says of some rows is on one device from what it says on the CPU, over every number."""

    def numbers(said):
        if isinstance(said, dict | list):
            return [n for part in (said.values() if isinstance(said, dict) else said) for n in numbers(part)]
        return [said] if isinstance(said, float) else []

    here, there = (numbers(model.predict(rows, device=on).to_dicts()) for on in (device, "cpu"))
    assert len(here) == len(there), "the two answer for different records"
    return max(abs(one - other) for one, other in zip(here, there, strict=True))


def extras(report, rf, device, wanted, model, asked):
    """What only a card needs checked."""
    splits = []

    class Splits(logging.Handler):
        def emit(self, record):
            if hasattr(record, "accumulate"):
                splits.append(record.getMessage())

    logging.getLogger("relflow").addHandler(Splits())
    logging.getLogger("relflow").setLevel(logging.INFO)
    pair = {"devices": 2} if "two" in wanted else {}
    if "speed" in wanted:
        report.found["rows a second"] = {}
        for name, count, width, batch in (
            ("small", 8192, 128, 64),
            ("medium", 24576, 256, 512),
            ("large", 49152, 512, 2048),
        ):
            rows, big = buyers(count, 32), wide(rf, 32, width)
            report.begin(f"speed, {name}")
            big.fit(rows, epochs=4, batch_size=batch, device=device)
            report.end()
            report.found["rows a second"][name] = pace(rows, big)
    if "memory" in wanted:
        rows, big = buyers(16384, 64), wide(rf, 64, 256)
        splits.clear()
        report.begin("memory")
        big.fit(rows, epochs=1, batch_size=len(rows), device=device)
        report.end(split=splits[-1:])
    if "two" in wanted:
        rows, found = buyers(24576, 32), {}
        report.begin("two cards")
        for name, more in (("two", pair), ("one", {})):
            big = wide(rf, 32, 128)
            big.fit(rows, epochs=4, batch_size=512, device=device, accumulate=1, **more)
            found[name] = {"rows a second": pace(rows, big), "loss": big.history[-1]["loss"]}
        report.end(cards=found)
    if "starve" in wanted:
        rows = buyers(32768, 64)
        report.begin("starve")
        try:
            batch = len(rows) // (2 if pair else 1)
            wide(rf, 64, 512).fit(rows, epochs=1, batch_size=batch, device=device, accumulate=1, **pair)
        except MemoryError as error:
            report.end(starved=str(error))
        wide(rf, 8, 64).fit(buyers(512, 4), epochs=1, device=device, **pair)
        assert "starved" in report.found, "the card had room for all of it"
    if "threads" in wanted:
        report.begin("threads")
        held = [int(smi("memory.used"))]
        for _ in range(3):
            for _ in range(20):
                thread = threading.Thread(target=lambda: model.predict(asked, device=device))
                thread.start()
                thread.join()
            held.append(int(smi("memory.used")))
        report.end(held=held)
        assert held[-1] < held[1] + 200, "every thread leaves memory on the card"


def main():
    device, rows = (sys.argv[1:] + ["auto"])[0], int((sys.argv[2:] + ["2000"])[0])
    wanted, report = sys.argv[3:], Report(device)
    try:
        if "torch" in wanted:
            report.begin("torch")
            import torch

            square = torch.ones(512, 512, device="cuda") @ torch.ones(512, 512, device="cuda")
            report.end(torch=f"{torch.__version__}, {float(square[0, 0])}")
        report.begin("import")
        import relflow as rf

        report.end(version=rf.__version__)
        model, asked = basics(report, rf, device, rows)
        extras(report, rf, device, wanted, model, asked)
        report.found |= {"ok": True, "at": "done"}
    except BaseException as error:  # noqa: BLE001 (a panic in the library is one, and the line has to say so)
        report.found["error"] = f"{type(error).__name__}: {error}"[:1500]
    print("RESULT " + json.dumps(report.found), flush=True)
    os._exit(0 if report.found["ok"] else 1)  # a card that failed may not let go of its threads


if __name__ == "__main__":
    main()
