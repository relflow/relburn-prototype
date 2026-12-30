# relflow

Models of nested records: a class names the fields of a record and the lists it holds, and the model learns to predict
any of them. This is a **release candidate of 0.8**, which is written in Rust, on [Burn](https://burn.dev), and needs no
PyTorch.

```bash
pip install relflow==0.8.0rc2
```

`pip install relflow` still brings 0.7. The two differ, and a model saved by one does not load in the other: see
[Coming from 0.7](#coming-from-07).

```python
import numpy as np
import polars as pl
import relflow as rf


class Order(rf.Branch):
    amount = rf.Number
    channel = rf.Category


class Customer(rf.Model):
    age = rf.Number
    plan = rf.Category
    orders = Order(length=32)  # a list of records, of any length in the data
    churn = rf.Boolean(predict=True)


def customers(count, seed):
    """Made-up customers. Those on the basic plan, and those without orders, leave more often."""
    draw = np.random.default_rng(seed)
    rows = []
    for number in range(count):
        plan = str(draw.choice(["basic", "plus", "pro"]))
        amounts = draw.gamma(2.0, 30.0, draw.integers(0, 6))
        orders = [{"amount": float(amount), "channel": str(draw.choice(["web", "store"]))} for amount in amounts]
        churn = bool(draw.random() < 0.1 + 0.4 * (plan == "basic") + 0.3 * (not orders))
        rows.append({"id": number, "age": float(draw.integers(18, 80)), "plan": plan, "orders": orders, "churn": churn})
    return pl.DataFrame(rows)


model = Customer(preset="small")
model.fit(customers(4000, seed=0), validate=customers(500, seed=1), epochs=5)
print(model.test(customers(1000, seed=2)))  # the target's loss and metrics on new rows
print(model.predict(customers(3, seed=3), retain=["id"]))  # a Polars frame, nested like the input
model.save("churn.rf")
print(Customer.load("churn.rf"))
```

Rows also come from Parquet, CSV and JSON files, local or remote, from Polars, Arrow and DuckDB, and from functions that
make them. `relflow serve churn.rf` answers over HTTP.

## Where it runs

pip takes the wheel that fits, for Python 3.12 and later:

| | trains and predicts on | download |
| --- | --- | --- |
| Linux on x86-64, glibc 2.34 or later: RHEL 9, Ubuntu 22.04, Debian 12 and newer | NVIDIA's cards, and the CPU where there is none | 62 MB |
| Linux on x86-64, glibc 2.28 or later: RHEL 8 | the CPU | 16 MB |
| Linux on 64-bit ARM, glibc 2.28 or later | the CPU | 14 MB |
| Windows on x86-64 | NVIDIA's cards, and the CPU where there is none | 55 MB |
| macOS 11 or later on Apple silicon | the CPU | 14 MB |

A card needs NVIDIA's driver, 580 or newer, and no CUDA toolkit. A model's first fit on a card compiles its kernels for
two to four minutes, and longer on Windows. They are kept in `~/.cache/cubecl`, so its later fits start within seconds.
`device="cpu"` leaves the card alone. Apple's cards are not used, and there is no wheel for Macs with Intel's processors.

## Coming from 0.7

Models are declared alike: `rf.Model`, `rf.Branch` and the same data types. What changes most:

| 0.7 | 0.8 |
| --- | --- |
| `d_model`, `n_heads`, `ffnx`, `n_groups` | `width`, `heads`, `expand`, `groups` |
| `mixer=rf.Transformer(n_layers=2)`, `reduction=rf.Attention(n_outputs=4)` | `layers=2`, `outputs=4` |
| `query=` | `source=`, in the same language |
| `ArrowDataModule`, `PolarsDataModule`, `DuckDBDataModule`, `SyntheticDataModule` | `rf.Data`, or the data bare |
| processors attach to the data module and to the deployment | they belong to the model, and are saved with it |
| `max_epochs`, `max_steps`, `gradient_clip_val`, `rf.EMA`, `rf.EarlyStopping` | `fit(epochs=, steps=, clip=, average=)`, `rf.Checkpoint(patience=)` |
| statistics grow while training | `model.profile` reads them first, from all rows or a sample |
| predictions as envelopes of state and content | a Polars frame with a column for each target |
| `strip=` and `cased=` on labels | a processor trims or lowercases text |
| `rf.Text` runs a pretrained transformer | it weighs WordPieces through a table that trains with the model |
| `rf.Image`, `rf.Audio`, `rf.Video`, data types of your own in Python | not yet |

Until 1.0, a minor version may change the Python API and the model file's format.

Apache-2.0. `THIRD-PARTY-NOTICES.txt` in the package lists what the wheels bundle, NVIDIA's libdevice among it.
