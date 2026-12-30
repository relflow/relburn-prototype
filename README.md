# relflow

Models of nested records: a class names the fields of a record and the lists it holds, and the model learns to predict
any of them. Version 0.8 is written in Rust, on [Burn](https://burn.dev), and needs no PyTorch: encoding, the network,
training and serving. Declaring models and writing processors is Python, as in
[relflow 0.7](https://github.com/relflow/relflow).

```python
import relflow as rf

class Order(rf.Branch):
    amount = rf.Number
    channel = rf.Category
    returned = rf.Boolean(predict=True)      # one prediction per order

class Customer(rf.Model):
    age = rf.Number
    plan = rf.Category
    orders = Order(length=32)                # a list of records, of any length in the data
    churn = rf.Boolean(predict=True)

model = Customer(preset="small")
model.fit("customers/train/*.parquet", validate="customers/valid/*.parquet")
model.predict("customers/new.parquet", into="churn.parquet", retain=["customer_id"])
model.save("churn.rf")
```

This is a release candidate, for one machine. [What is missing](#what-is-missing) says what 0.7 has and this has not
yet, and [Coming from relflow 0.7](#coming-from-relflow-07) what reads differently.

## Install

```bash
pip install relflow==0.8.0rc1
```

It needs Linux and Python 3.12 or later, but not its free-threaded builds. pip takes the first wheel that fits, and
with it numpy, Polars, pyarrow, PyYAML and rich:

| wheel | for | runs on | size |
| --- | --- | --- | --- |
| `cuda` | Linux on x86-64, glibc 2.34 or later, as in RHEL 9, Ubuntu 22.04 and Debian 12 | NVIDIA's cards, and the CPU where there is none | 62 MB |
| `cpu` | Linux on x86-64, glibc 2.28 or later, as in RHEL 8 | the CPU | 16 MB |
| `arm` | Linux on 64-bit ARM, glibc 2.28 or later | the CPU | 14 MB |

Polars needs a processor with AVX2 on x86-64, which those since 2013 have.

To build it from this checkout instead, take Rust from rustup, in the version `rust-toolchain.toml` names:

```bash
uv venv && uv pip install maturin
.venv/bin/maturin develop --release                          # the Python package, into this checkout's venv
scripts/wheels.sh                                            # the three wheels, in containers
```

Tests: `cargo test --release --features serve`, and `pytest` once `uv pip install duckdb pytest` has brought
what it needs.

### Try it

Made-up customers, so that the example above runs without data of your own:

```python
import numpy as np
import pyarrow as pa
import relflow as rf

draw = np.random.default_rng(0)


def customers(count):
    """Customers on the basic plan, and those with no orders, leave more often."""
    rows = []
    for number in range(count):
        plan = str(draw.choice(["basic", "plus", "pro"]))
        orders = [
            {
                "amount": float(draw.gamma(2.0, 30.0)),
                "channel": str(draw.choice(["web", "store", "phone"])),
                "returned": bool(draw.random() < 0.1),
            }
            for _ in range(draw.integers(0, 6))
        ]
        churn = bool(draw.random() < 0.15 + 0.2 * (plan == "basic") + 0.1 * (not orders))
        rows.append({"customer_id": number, "age": float(draw.integers(18, 80)), "plan": plan, "orders": orders,
                     "churn": churn})
    return pa.Table.from_pylist(rows)


class Order(rf.Branch):
    amount = rf.Number
    channel = rf.Category
    returned = rf.Boolean(predict=True)


class Customer(rf.Model):
    age = rf.Number
    plan = rf.Category
    orders = Order(length=32)
    churn = rf.Boolean(predict=True)


model = Customer(preset="small")
model.fit(customers(2000), validate=customers(500), epochs=3)
print(model.history[-1])                                    # the last epoch: its losses, steps and seconds
print(model.test(customers(500)))                           # each target's losses and metrics on new rows
print(model.predict(customers(3), retain=["customer_id"]))  # a Polars frame: a column per target, nested like the input
model.save("models/churn.rf")
print(Customer.load("models/churn.rf"))                     # the model again, as its file holds it
```

It takes about two seconds on eight cores. Each target comes back as a `value`, its `probability` and `present`, the
probability that there is a value at all; `orders` comes back as a list of as many records as went in, each with
its `returned`. While it trains, `fit` shows one line in a terminal or a notebook that says how far it is.

### On an NVIDIA card

`--features cuda` builds in Burn's CUDA backend, and models then train and predict on the first card they find:

```bash
. scripts/gpu-env.sh                                               # what a build and a run need: see below
.venv/bin/maturin develop --release --features python,serve,cuda
```

```python
model.fit(train, validate=valid)                    # device="auto": the card, or the CPU where there is none
model.predict(new, device="cpu")                    # or say which: "cpu", "cuda:0"
```

It was measured on one RTX 3090 with NVIDIA's driver 580, which speaks CUDA 13.0. What it needs:

- **No LLVM and no CUDA toolkit to build with.** The first build downloads the LLVM 23 that CubeCL compiles kernels
  with, 320 MB, to `~/.local/share/tracel`. A wheel of this build is 62 MB.
- **NVIDIA's driver to run with**, and nothing else for a wheel of `scripts/wheels.sh`. Without a driver it uses the
  CPU.
- **CUDA's math functions, for a build of your own.** CubeCL compiles kernels with them, from
  `nvvm/libdevice/libdevice.10.bc` under `CUDA_PATH`. A wheel of `scripts/wheels.sh` holds the file. A CUDA toolkit has
  it, and so does the Triton wheel that PyTorch installs, where `scripts/gpu-env.sh` finds it. Without it the first
  fit raises `ValueError`, whose last line says that libdevice.10.bc was not found and to set `CUDA_PATH`.
- **Time to compile, once.** CubeCL compiles each kernel the first time a model runs it, and times a few ways of
  running some. A model's first fit spends two to four minutes on that; its later fits, in any process, spend
  seconds, because the kernels are kept: in `~/.cache/cubecl`, or under `target/` when the run starts inside a Cargo
  workspace. Processes that run at the same time have a store each, `default.db`, `default-2.db` and so on, so the
  second on a machine compiles for itself once.
- **Its own `cubecl.toml`, if you want one.** CubeCL reads its settings from a `cubecl.toml` in the working
  directory or above it. Where there is one, relflow leaves every setting to it, kept kernels too, so the file
  has to ask for them. The script writes this one, whose `minimal` level makes a first fit about a tenth shorter:

  ```toml
  [autotune]
  level = "minimal"

  [compilation]
  cache = true
  ```

A fit on a card finds how many rows it can train at once: [Training](#training) says how. Running out of the
card's memory raises `MemoryError`, which says how many rows were held at once and what to lower, and the process
carries on.

**In containers and on rented cards**, a fresh machine compiles every kernel again, for two to six minutes, and pays for
the card while it does. Keep what the first fit compiled, CubeCL's kernels and what NVIDIA's driver made of them, and
put it back before the next. CubeCL's store needs a disk of the machine's own: on a Modal Volume it keeps nothing and
says nothing, and other network drives may do the same. So copy it in and out:

```python
STORES = {".cache/cubecl": "cubecl", ".nv": "nv"}                    # under the home folder, and under /kernels

def before():
    for here, there in STORES.items():
        if (Path("/kernels") / there).exists():
            shutil.copytree(Path("/kernels") / there, Path.home() / here, dirs_exist_ok=True)

def after():                                                          # and then volume.commit(), on Modal
    for here, there in STORES.items():
        shutil.copytree(Path.home() / here, Path("/kernels") / there, dirs_exist_ok=True)
```

### Where it runs

`scripts/compat/check.py` fits, predicts, saves and loads a small model with every common kind of field, and holds a
card's predictions against the CPU's. On 2026-12-24 it passed on the wheels of `scripts/wheels.sh`:

- **Linux systems** (`scripts/compat/systems.sh`): RHEL 8 and 9, AlmaLinux 8, Amazon Linux 2023, Ubuntu 20.04 to 26.04,
  Debian 12 and 13, and Fedora 45, on Python 3.12 to 3.15. Alpine and free-threaded Python have no wheel.
- **64-bit ARM**: a Neoverse V1 server.
- **NVIDIA cards** (`scripts/compat/cards.py`, on Modal): the RTX 3090 here with driver 580, and with driver 620 a T4,
  L4, A10, L40S, A100, RTX PRO 6000 Blackwell, H100, H200, B200 and B300. The GPU tests pass on each generation. Newer
  cards multiply in TF32, so their predictions differ from the CPU's by about 0.0001, and a T4's do not. With
  `devices=2`, two T4s train 1.6 times as fast as one, and two L4s 1.2 to 1.4 times.
- **Not tried**: macOS, Windows, AMD's and Apple's cards, and NVIDIA drivers before 580.

How fast the cards train, in rows a second against the RTX 3090 beside a Ryzen 7950X3D. The rows have 32 orders on
average, in batches of 64 at width 128, of 512 at 256, and of 2,048 at 512:

| card | $ an hour | 64 | 512 | 2,048 |
| --- | --- | --- | --- | --- |
| RTX 3090, here | | 2,805 | 6,519 | 2,660 |
| T4 | 0.54 | 0.34x | 0.20x | |
| L4 | 0.74 | 0.32x | 0.42x | 0.43x |
| A10 | 0.99 | 0.49x | 0.60x | 0.59x |
| L40S | 1.99 | 0.62x | 1.11x | 1.26x |
| A100, 40 GB | 2.19 | 0.44x | 0.95x | 1.17x |
| A100, 80 GB | 2.69 | 0.52x | 1.11x | 1.29x |
| RTX PRO 6000 | 3.39 | 0.76x | 1.93x | 2.20x |
| H100 | 4.29 | 0.46x | 1.34x | 1.98x |
| H200 | 4.99 | 0.50x | 1.52x | 1.97x |
| B200 | 7.49 | 0.52x | 1.48x | 2.49x |
| B300 | 8.99 | 0.57x | 1.56x | 2.53x |

One to three runs each on Modal, with its prices of that day; the B200 varied by a quarter between two. Small batches
wait for the host's CPU more than for the card. A T4 has no room for the largest batch at once.

A timestamp in a named zone needs the system's time zone files, which plain Ubuntu and RHEL containers lack: install
their `tzdata` package. UTC needs none.

## Fields and data

### Data types

| Type | Reads | Predicts |
| --- | --- | --- |
| `rf.Number` | integers, floats, decimals | `value`, and `cleared` with a [`hurdle`](#objectives-hurdles-gaps-and-groups) |
| `rf.Category` | text, bytes, integers, floats, booleans | `value`, of the type of its column, `probability`, `top` |
| `rf.Boolean` | booleans, 1 and 0 | `value`, the likelier answer, and `probability`, how likely `True` is |
| `rf.Duration` | the time between two dates, timestamps or ISO 8601 texts, in fixed units | `value` |
| `rf.Vector` | lists of a fixed number of numbers, such as embeddings | `value`, a list as long |
| `rf.Coordinates` | `[latitude, longitude]` pairs, or a latitude and a longitude column | `value`, a pair |
| `rf.Hash` | identities, such as user ids: integers, text or bytes | nothing |
| `rf.Enum` | one of labels declared in order: booleans, integers, floats, text or bytes | `value`, one of the labels, and its `probability` |
| `rf.Ordinal` | integer ranks, or labels declared in rank order | `value`: the nearest rank, or its label, and `cleared` with a `hurdle` |
| `rf.Group` | labels too many to learn a vector each: one number for each of a few learned groups | nothing |
| `rf.Period` | where moments fall in the calendar: dates, timestamps in any zone, or ISO 8601 text | nothing |
| `rf.Set` | any number of labels in no order, such as tags: lists of booleans, integers, floats, text or bytes | `members`: each label learned, with the probability that it is one, or those above `threshold` |
| `rf.Text` | text, as the weighted WordPieces of bert-base-uncased, through one table every `Text` field shares | nothing |

The four that predict nothing are read alone, and `predict=True` on one is an error.

Duration and Period read text alike, as Arrow's own cast from text reads it: a date, `2026-01-31`, alone or with
a time, `2026-01-31T09:30` or `2026-01-31 09:30:00.250`, and maybe `Z` or an offset, `+02:00`, which turns it to
UTC. Whitespace around it is ignored. Blank text and `"NaT"`, in any case, are missing values, as a null is. Any
other text is a mistake: it fails training, and only its own row when predicting or serving.

Each type has a class, whose options Rust checks where a field is declared: `rf.Category(unknown=2)` raises
`ValueError: Category: unknown: must be below 1, got 2`, and `unknown="x"` a `TypeError`. For the same
settings on many fields, bind them once with a partial:

```python
Money = functools.partial(rf.Number, objective="huber")

class Order(rf.Branch):
    price = Money
    tax = Money(source="vat")
```

A type sees the values of one field as a flat Arrow column without nulls. The core does the rest: nulls and other
states, nesting, batching, augmented copies, the probability that there is a value at all.

The types are written in Rust. [ARCHITECTURE.md](ARCHITECTURE.md#where-to-add-a-part) says how to add one to a build of
your own, or another mixer or reducer.

### Data

A model's methods read an `rf.Data`, or the data bare, which they read as `rf.Data(data)` does: by its type. Nothing
is read until a method starts, each method reads its data afresh, and training reads it again on every epoch:

```python
model.fit("orders/*.parquet")                                   # local: Parquet, Arrow IPC, CSV, JSON lines and ORC
model.fit(["2025.parquet", "2026.parquet"])                     # or a list of files, read in its order as one
model.fit("s3://shop/orders/")                                  # remote: Parquet by row group across readers
model.fit(orders_frame)                                         # polars: a DataFrame, or a LazyFrame run on every pass
model.fit(orders_table)                                         # arrow: tables, readers, datasets, pandas frames, DuckDB relations
model.fit(lambda: ({"id": at, "orders": [...]} for at in range(10_000)))  # generator: records a function makes afresh
model.fit(rf.Data.duckdb("SELECT * FROM read_parquet('orders/*.parquet') ORDER BY id"))
```

Name a module for what the data cannot say, as in `rf.Data.duckdb(sql, database="shop.duckdb", parameters={"year":
2026})`. Parquet is read a row group at a time and only in the columns the model's fields need; other formats go through
`pyarrow.dataset`. Files that need settings are a Polars scan or a pyarrow dataset, such as `pl.scan_csv("orders.csv",
separator=";")` or `ds.dataset("orders/", partitioning="hive")`. An object store takes its settings and credentials from
the environment, such as `AWS_REGION` and `AWS_ACCESS_KEY_ID`. A function may return anything above, yield record
batches, or yield records one at a time, which are read thousands at a time with the columns of the first ones, or those
of its `schema=`. Joins are yours: in SQL, in Polars, or staged as files.

A Data also says how much to read, and how:

```python
train = rf.Data("orders/*.parquet", sample=0.5)   # each row with a chance of a half, for fit and validate
model.fit(train, validate=rf.Data("valid/*.parquet", sample=10_000), shuffle=10_000)   # or the first 10,000
model.predict(rf.Data("s3://shop/new/", readers=16, chunk=4096), into="churn.parquet")
```

`sample` is a float for a share of the rows, each read with that chance, and an int for a number of them: an epoch's
first after shuffling, or the first in order. `1.0` is every row and `1` one row. A Data never changes once made,
and one goes to every method that needs it. `profile` reads as much of its Data as `sample` says, in order, as `fit`
does when it profiles its training data itself. `test`, `predict` and `encode` read all of their data, so they refuse
a Data that sets `sample`.

### Processors

```python
class Customer(rf.Model):
    age = rf.Number
    ...

    @rf.preprocess
    def ages(frame, year: int = 2026):
        return frame.with_columns(age=year - pl.col("born"))


@rf.postprocess
def verdict(frame, above: float = 0.5):
    return frame.with_columns(leaves=pl.col("churn").struct.field("probability") > above)


model = Customer(postprocess=verdict.partial(above=0.4))
```

They take a `polars.DataFrame`, or a `pyarrow.Table` if annotated so. They belong to the model and are saved with it,
bound arguments included: training, `predict` and the server all run the same ones, so requests cannot be prepared
differently from training data. A saved model refers to them by import path, so they must live in a module.

## Reading nested data

A field reads the column named like it, and a branch the list named like it. `source=` has either read anything else,
by its path from the record at hand:

| A path | Reads |
| --- | --- |
| `billing.total` | a member of a struct |
| `../signup`, `/signup` | the record above, or the model's own |
| `scores[-1]` | an element of a list, here the last |
| `events[-32:]` | a slice of a list, as Python slices |
| `labels[*].name` | a value from every element, for a type that takes lists, such as `rf.Set` |
| `metrics["risk score"]` | a map's value at a key |
| `["job code"]` | a column whose name is no plain word |

```python
class Event(rf.Branch):
    at = rf.Index(source="meta.at")
    amount = rf.Number
    risk = rf.Number(source='metrics["risk score"]')
    plan = rf.Category(source="../plan")                # the customer's, beside every event

model = rf.Model(
    source="payload",                                    # the object in each row that holds the record
    plan=rf.Category,
    last=rf.Number(source="scores[-1]"),
    events=Event(source="history.events[-32:]"),
    churn=rf.Boolean(predict=True),
)
```

What a path does not reach, such as the last element of an empty list or a member of a missing struct, is absent, which
is not null: the model sees nothing there and learns nothing from it. A row without the object that the model's
`source` names is predicted as null. Predictions nest as the records a branch selects, one entry each. A column or a
list that the data lacks altogether is an error, as a misspelled one would be. `hide=` and `rf.reconstruct(query=)` take
the same paths, to a Boolean in the record that declares them.

## How a list computes

A branch turns its list into a few tokens that its parent reads beside its own fields. The records read each other
`layers` times, and then `outputs` learned queries read them all, each making one token:

```python
orders = Order(length=32, layers=2, outputs=4)              # more to read, more to say
totals = Order(length=32, layers=0, reducer="mean")         # no mixer: the mean of the records as they are
model = Customer(preset="small", width=64, layers=3)        # the model's own record takes the same settings
```

`heads`, `expand` and `dropout` shape both steps. A setting left out, or given as `None`, is the preset's, so giving one
changes no other. `model.update(rf.get("/orders"), outputs=8)` changes a trained model, and what still fits keeps its
weights.

## Lists in time

An index places the records of a list at their value of a column, such as when they happened, instead of at
their order. The list's attention then sees the time between two records rather than how many lie between
them.

```python
class Order(rf.Branch):
    placed = rf.Index(granularity="hours")   # integers, dates or timestamps
    amount = rf.Number
```

Positions count from the first record of each list, so records need not be sorted. Dates and times count
`granularity` units, days by default, and integers count their own. Every record a list keeps needs one. An
index is never embedded or predicted: to use the same column as a feature, declare another field that reads it.

### Records as steps

A series, such as a sensor's readings or a shop's days, reads best as one token for each record, each seeing only the
records before it:

```python
class Day(rf.Branch):
    sold = rf.Number
    price = rf.Number
    weekday = rf.Enum(*range(7))

days = Day.series(length=336)
```

`Branch.series` is any branch with three settings, and each can be given by itself:

| Setting | What it does |
| --- | --- |
| `fieldwise=False` | pools the fields of a record into one token. A target in the list is read from its record's token |
| `causal=True` | lets a record see itself and those before it in the list, so that a target learns from the past alone |
| `mixer="convolution"` | mixes neighbouring records with convolutions, instead of every pair with attention. Left out, `layers` is as many as see the whole list |

The last two imply the first. The data brings the records in their order, the oldest first; nothing sorts them. On an
RTX 3090, lists of 336 records of three fields train 1.9 times faster as records than as fields, and 2.3 times with the
convolution.
[Tasks](#tasks) can forecast the end of such a list, or learn from it without any answers.

## Objectives, hurdles, gaps and groups

A number is trained on `objective="mae"` unless it says otherwise: absolute error on a signed log scale, beside the
absolute error in its own units, so it predicts a median. `"mse"` predicts a mean, and `"huber"` lies between.
`rf.Number`, `rf.Duration` and `rf.Ordinal` take it, as `rf.Vector` takes its own.

Many numbers hold one value far more often than any other: the refund that was not paid, the event nobody joined, a
share of none or of all. A regression answers something near it, and never says how likely it is. `hurdle=` names the
value, or several, on `rf.Number` and `rf.Ordinal`:

```python
class Order(rf.Model):
    total = rf.Number
    carrier = rf.Category
    refund = rf.Number(predict=True, hurdle=0)
    returned = rf.Number(predict=True, hurdle=(0, 1))   # the share of its items sent back
```

The prediction then also holds `cleared`, the chance that the number is none of the hurdle's values: here, that there is
a refund at all. Under `mae` its `value` is exactly the one that is at least as likely as not, and another number
elsewhere. `mse` and `huber` predict means, which lie between, so there `cleared` stands beside a `value` like the one
without a hurdle. A missing number is still missing, not a zero.

The values that a hurdle names are a state of their own. A [profile](#profiles) counts them apart, as `hurdle`, so a
day with more of them shows as a drift. The number is scaled by the others and learned from them alone, and what it
answers is still for the whole: where one order in four has no refund, the median of all is a smaller refund than the
median of those paid. So a number that is mostly zero can be large: where 94% of posts have no votes, answers for those
that should have ten or more are 0.3 of the best ones without a hurdle, and 0.9 with one. Name every value that the
answers pile up at, and don't expect a hurdle to lower every error: experiments
[P914](evidence/experiments/P914.py) and [P917](evidence/experiments/P917.py) measure what it does.

A duration with `delta=True` measures each moment from the one in the record before it, in the list as the data
holds it, before it is cropped to its `length`. The first record of a list has none.

```python
class Event(rf.Branch):
    gap = rf.Duration(source="at", delta=True, granularity="hours")
```

A Group is for fields with very many different labels, such as a million users. A Category learns a vector as wide as
the model for each of them. A Group learns one number for each of its groups, and reads a label as the group it leans to
most. In a model 64 wide, 20,000 labels take 2,098,560 parameters as a Category and 264,072 as `rf.Group(8)`.

`rf.Group.assignments(model, "/store")` says which group each store learned leans to, with its leaning to every
group: `{"north-12": {"group": 2, "probabilities": (0.1, 0.2, 0.7)}, ...}`.

`rf.Group.assign(model, "/store", "north-13", 2)` pins a store to group 2, and training goes on from there. A store the
field never learned is learned now. Saved models keep it. `rf.Group.override` pins stores only while a `with` block
runs, then puts back how they leaned before:

```python
with rf.Group.override(model, "/store", {"north-13": 2, "south-1": 0}):
    model.predict(rows)
```

Both refuse while the model trains, evaluates or predicts, or while an override lasts; during an override the model
cannot be saved or changed either. They need a model that has seen data and a Group that is active, and labels a
column can hold.

Category, Set and Group learn their labels as relflow 0.7's online vocabulary does, in the order they come. Profiling
the data, which `fit` does first if nothing was profiled, learns every label it reads; training learns the ones the
profile did not read, as it reads them, growing their tables and keeping what the rows already learned. So a profile of
a sample, `rf.Data(..., sample=0.01)`, is enough to start with. Validating, testing and predicting only look labels up:
one never learned reads as unknown. `model.profiled.learned("/plan")` gives a field's `labels` in order, and beside them
their `counts`: how often each was read, by the profile and by training.

A label is one thing to every Category and Set of a model. Its vector is in one table that they all read, so a city
where a customer lives and one they flew to are learned together, and a field that rarely holds a label reads what the
others learned of it. Each field still keeps its own labels, in the order it learned them, which is the order its
predictions have, and its own counts. One that only another field has learned reads as unknown. A Group shares nothing:
how its labels lean is its own.

So equal labels should mean the same thing. Where they don't, as with a store numbered 1 and a status of 1, name them
apart in a processor. Labels match to the letter, so trim or lowercase text there too:

```python
@rf.preprocess
def labels(frame):
    return frame.with_columns(
        pl.format("store {}", "store").alias("store"),
        pl.col("city").str.strip_chars().str.to_lowercase(),
    )
```

`model.encode(rows, strata="train")` learns the labels in rows without a step. Before validating, a field whose labels
were read fewer than 10 times warns of them, on the `relflow` logger. Several devices admit each step's labels in
the order of the devices, as relflow 0.7's do; a checkpoint holds the labels admitted so far, and a run resumed from it
goes on admitting.

## Profiles

Before it trains, a model reads its data once and measures it: its profile, an `rf.Profile`. Every field counts its
cells by state: `valued`; `hurdle`, a value that its [`hurdle`](#objectives-hurdles-gaps-and-groups) names; `null`;
`absent`, out of its [path](#reading-nested-data)'s reach; `padded`, places past the end of a list up to its branch's
`length`; `masked`; and `other`, a value that means nothing to the type, such as NaN. Every branch counts its lists, how
long they are and how many were cut. Each type adds a fingerprint of the valued cells, which keeps to a fixed size
however many rows are read:

| Type | Its profile keeps |
| --- | --- |
| Number, Duration, Ordinal | a t-digest of 100 centroids, from which come the mean and deviation it reads values by, and any percentile |
| Category, Set, Group | each label read and how often, in the order they were first read: the labels the model starts with. A Set also keeps a digest of how many labels a set holds |
| Enum, Boolean | how often each declared label, or each of true and false, was read |
| Text | how many texts hold each WordPiece and how often it was read, and a digest of how many a text holds |
| Hash | how often values repeat: how many were read, and a sample of 1,024 distinct ones, by hash, with their counts. No value itself |
| Period | how many moments fall on each place of every part of the calendar, whichever parts the field reads |
| Vector | each coordinate's mean and variance |
| Coordinates | the mean place and how far places spread from it, and a t-digest of the latitudes and one of the longitudes |

```python
profile = model.profile(rf.Data("orders/*.parquet", sample=0.01))   # measures; the model does not change
model.fit(train, validate, profile=profile)       # binds the model to it, reads nothing to measure, and returns it
model.profiled                                     # the profile the model is bound to, with the labels training learned
profile.save("orders.profile")                     # or .json(), or pickle; rf.Profile.load also reads a model or checkpoint
today = model.profile(rf.Data("s3://shop/orders/2026-12-21/"))
today.drift(model.profiled)                        # a Polars frame: field, type, part, score and measures
```

`fit` profiles its training data itself when the model has not seen data, reading as much of it as an epoch does,
so a `sample` profiles a sample. Every model file and checkpoint holds the profile its model is bound to. Profiles
of other rows of the same model's fields merge as if one pass had read both, so the profiles of shards, or of days,
add up: `monday.merge(tuesday)`. `profile.table()` gives a row per field, and `profile.lists()` a row per branch,
with the lengths that 50%, 90% and 99% of its lists stay within before its `length` cuts them, to choose that by.

`drift` scores each part of each field from 0, the same, to 1, nothing in common: the `states` of its cells, its
`values`, and the `lengths` of each branch's lists. Numbers are scored by the Kolmogorov-Smirnov statistic; labels,
WordPieces, states, parts of the calendar and how values repeat by the Jensen-Shannon distance; and vectors by the
Hellinger distance of the coordinate that moved most; each less what sampling alone gives two samples of the same data
at most, about ninety-nine times in a hundred. So fresh samples of the same data almost always score nothing, however
few rows they hold and however many labels, and a score is how far the data moved beyond that. The measures behind it
come with it, such as `ks`, or `unseen`, the share of values the reference never read. `times_noise` tells a small move
from chance: under 1 is chance, and over 2 almost certainly is not. The labels of a Category, Set
or Group also come with `vanished_mass`, the share of the reference on labels the new data never read, and
`missed_from_current` and `missed_from_reference`, how surprising it is, in powers of ten, that one side holds none of
the labels it lacks: 0 where chance explains it. A field of numbers, durations or ordinals also comes with `mean_z` and
`log_mean_z`, Welch's z of how far the mean of its values and of their logarithms moved, and `log_sd_ratio`, the natural
logarithm of how many times as widely its values spread, each left out where there is no spread to compare by. The two z
are left out too where a side holds fewer than 30 values, as a few skewed values often read as moved when they did not,
and the ratio where one holds fewer than two. These z take rows or records (inside a list, records) to be independent of
each other, so where they come in clumps, such as many orders of one customer, they read further beyond chance than they
are, and heavy tails can overstate them too. P901 to P913 under [evidence](evidence/README.md#profile) check which
moves score over 0.1, and that fresh samples stay under it.

## Training

```python
model.fit(train, validate, epochs=20, learning_rate=3e-4, weight_decay=0.01, batch_size=512)
model.fit(train, validate, checkpoint=rf.Checkpoint(keep="best", patience=3))   # stops early, ends with its best epoch
model.fit(train, validate, checkpoint=rf.Checkpoint(path="runs/churn", every=500, resume=True))
```

Settings left out come from the model's preset, and `fit(preset=...)` takes another recipe for one run. The learning
rate stays as given for the whole run. `rf.Checkpoint` says what a run saves, which weights it ends with, and when it
stops: with a `path`, `last.rf` after every epoch and `every` so many steps, and `best.rf` at each better epoch. With
`resume=True` the same command starts a run and carries one on that was cut short, as if it had never stopped. Each
file opens with `rf.load` as the model its run would predict with. Without `checkpoint=` a run takes every epoch, ends
with its last weights and writes no file.

`fit` returns the profile the model is bound to, and `model.history` holds the report of each epoch of the last
fit. In a terminal or a notebook one line says how far the run is, and the `relflow` logger tells each epoch at
INFO, which `logging.basicConfig(level="INFO")` shows. Raising that logger's level turns off both. `on_step=` and
`on_epoch=` are called with each step's and each epoch's numbers and stop the run by returning False, and
`rf.Callback` hears the start, each step, each epoch, each checkpoint and the end.

`devices=2` trains a copy of the weights on each of two devices, and their gradients are averaged before the step, so
two devices step as one device accumulating two batches does.

On a card, a fit without `accumulate` finds how many rows to train at once. A batch's memory grows with the records
its rows hold, so the fit reads the first 65,536 rows its first epoch will draw, trains two steps on the heaviest
batch among them, and reads how much of the card's memory they took. While that is more than 80%, or the card runs
out, it halves the rows and adds up twice as many batches before each step, down to 8 rows: a step still learns from
`batch_size` rows. It logs what it found on the `relflow` logger, here for batches of 512 on a card of 24 GB:

```
fit trains its batch of 512 rows at once. Of the card's memory, two steps on the heaviest of its first batches took 49% at 512 rows.
```

With `accumulate` given, the fit trains `batch_size` rows at once as it is told, and reads nothing first.

## Tasks

A field, a list or the whole model can take tasks. `rf.reconstruct` hides values from the encoder and asks for them
back: a share of records at random, runs of neighbours, a few fields per batch, or wherever a Boolean column says so.
A task on a list or the model reaches every field beneath it but targets, which are answers already, and text, which
cannot be predicted.

```python
class Reading(rf.Branch):
    reference = rf.Number
    value = rf.Number(task=rf.reconstruct(query="held"))   # predict it where `held` is true

class Sensors(rf.Model):
    readings = Reading(length=8, ablate=0.1)                # drop a tenth of the lists while training
    level = rf.Number(task=rf.reconstruct(rate=0.35), hide=0.1)

model = Sensors(embed=True)                                 # also write each row's summary
model.encode(rows, strata="train", seed=0, epoch=0)         # where each value went, and labels admitted
model.fit(rows, jacobian=True)                              # no step works against any target
```

`rf.forecast` asks for the last records of a list, and `rf.contrast` learns from lists that have no answers at all:

```python
days = Day.series(length=90, task=rf.forecast(horizon=7, targets="sold", known="weekday"))
visits = Visit(length=200, task=rf.contrast())
```

A forecast learns from `length + horizon` records of each list. In the last `horizon` it hides everything but what is
`known` ahead, and asks for the targets. A prediction tells the records at the end of a list whose targets are null, or
all of them where the data has no such column.

A contrast cuts two overlapping windows out of each list of a batch, and learns which records of the two are the same,
against the other records and the other lists. It needs no target, so a model can learn from much unlabeled data first:
then `model.update(rf.get("/visits"), task=None)` drops the task, `model.extend` adds a target, and `fit` goes on.

Random draws change every epoch while training and repeat in validation and tests; predictions draw nothing, so only
queries ask for values there, and each answer says whether it was `inferred`. For training, `encode` also admits the
rows' labels, as a training step would; a field admits and counts every label of its column once, also those a task
hides or leaves unasked, as relflow 0.7 binds values before its tasks see them. `hide=` masks a value but asks nothing;
`ablate=` removes it, and its answer, while training; `rf.reconstruct(ignore=...)` keeps a branch's or the model's
task off the direct children it names. `embed=True` adds a column called `embedding`: a vector for each row, or a list
of them where the root's reduction has several outputs. `fit(jacobian=True)` weighs the targets' gradients with
UPGrad, as relflow 0.7's Jacobian descent does, at the cost of a pass per target each step. It works with `accumulate=`,
which weighs each batch on its own, and with `devices=`, which agree on one weighting per step, as relflow 0.7's ranks
do. Its extra passes read the tables as the labels admitted before the step grew them. A batch in which nothing is
asked still takes its step, as in relflow 0.7, but moves no weight. A run with tasks resumes from its checkpoint bit for
bit.

`model.objectives` lists what the model learns: its targets, the fields a task reconstructs or forecasts, and the lists
it contrasts. In `validate` and `test`, tasks hide and choose values as in training, the same every time from `seed=`,
and each reconstructed field is scored where its task chose a value. Tasks are settings like any other for `update`,
`extend`, `reset` and `delete` (`hide=`, `ablate=`, `task=` and `embed=`), and `rf.get("reconstruct")` picks the fields
a task reconstructs.

## Serving

```python
with model.serve(port=8000) as server:
    ...
```

```bash
relflow serve churn.rf --port 8000
```

| Request | Answer |
| --- | --- |
| `POST /predict` with a JSON object | `{"predictions": {...}, "error": null}`, or status 422 and the reason |
| `POST /predict` with a JSON array | an array of the same. A bad row gets its own error, and the others their predictions |
| `POST /predict` with an Arrow IPC stream | an Arrow IPC stream with a column called `error` |
| `GET /health`, `GET /schema` | whether it is up and how much is waiting; columns in and out |
| `GET /openapi.json` | all of the above in OpenAPI 3.1, every schema typed by the model's own columns |
| `GET /docs` | the model's fields and targets, and Swagger UI to try the routes |

Status 400 means the body could not be parsed, 415 an unknown content type, and 503 with `Retry-After` a full queue.
JSON is read with the types of the training data, so dates and whole numbers arrive as they did then. Predictions carry
the relflow version that saved the model in the header `X-RelFlow-Model-Version`, and an Arrow answer also in its
metadata as `relflow.model_version`, as relflow 0.7's do. `/docs` needs nothing from outside the server: Swagger UI's
files are part of the program.

How it stays fast:

- **No batching.** A request is answered by itself, as soon as one of the model's threads is free. The threads that read
  requests never run the model, so a long answer holds up no other connection.
- **Idle cores help.** The large products of a long list are shared out among the cores that are free.
- **No padding.** Lists are stored end to end with their bounds. A row with one long list does not make the others
  longer.
- **Loops of our own where they count.** GELU, softmax and the norm, which every token passes several times, are written
  so that the compiler vectorizes them.

## Command line

`relflow`, or `python -m relflow`, shows saved models, predicts with them and serves them. Its options have
the names Python's arguments have.

```bash
relflow inspect churn.rf                              # its fields, and what training measured of them
relflow predict churn.rf new/*.parquet --into said.parquet --retain customer_id
relflow serve churn.rf --port 8000
```

It exits 0 when done, 1 after an error, which it says in one line, and 2 for arguments it does not know. `--errors
column` predicts the rows it can and says what was wrong with the others. Processors a model names are imported from the
current directory, as `python -m` would.

To see whether some data fits a model before a long run, profile a few of its rows:
`model.profile(rf.Data("train/*.parquet", sample=128))` runs the processors on them and names a column that is missing
or of the wrong type, as `fit` would.

## Changing a trained model

Pick nodes of the record by address or by their settings, then change, add, remove or reset them. What stays keeps its
weights and statistics. What is new starts as at the start of training, and is measured when training next
starts.

```python
model["orders/late"].predict                                   # a field's settings, to read
model.select(rf.get("type") == "number", include_root=False)   # nodes, the root first
model.update(rf.get("/orders/late"), predict=False)            # a target becomes an input
model.update(rf.get("/plan"), active=False)                    # unread, but kept for active=True
model.extend(rf.get("/"), refund=rf.Number(predict=True))
model.delete(rf.get("address").matches("^/orders/items"))
model.reset(rf.get("/spend"))                                  # learn it again from scratch

with model.override(rf.get("/plan"), active=False):
    model.predict(rows)                                        # as if plan were not there
```

`rf.get("/plan")` picks the node at an address, and an address no node has raises KeyError, with the nearest one there
is. Predicates combine with `&`, `|` and `~`: `rf.get("predict")` alone picks booleans, and attributes compare with
`==`, `!=`, `is_in`, `matches`, `contains`, `is_null`, `is_not_null` and `exists`. `rf.predicate(function)`
takes any test of a node. A node's attributes are its settings, as declared, and `address`, `parent`,
`children`, `ancestors` and `descendants`. A saved model keeps what inactive fields learned. `extend` and `reset` draw
new weights from a generator of the package's own, which `rf.seed(7)` sets.

## Tracking

```python
model.fit(train, valid, on_step=print, log="run.jsonl")   # every step's metrics, and every epoch's
model.validate(valid)   # {"loss/validate": ..., ".spend/validate.rmse.content": ..., ...}
model.test(test)
model.history[-1]["metrics"]   # what validate would say of the weights of the last epoch
```

Metrics are named by address, pass and what they measure, as relflow 0.7 names them: `loss/train`,
`.orders.late/train.loss.state`, `throughput/train` in rows per second. `validate` and `test` measure every objective in
one pass, and `fit` does after each epoch. Each has its losses, how often its state is named right, such as whether
there is a value at all (`accuracy.state`), and what its type is measured by:

| Type | Metrics |
| --- | --- |
| Number, Duration, Ordinal, Vector | `mae.content` and `rmse.content`, in the target's own units, an Ordinal's before its rank is rounded, and with a `hurdle` `accuracy.hurdle`, how often its side is named right |
| Coordinates | the same, in metres along the ground |
| Boolean | `auc.content`, and `accuracy@0.5.content`, `precision@`, `recall@` and `specificity@` at each `threshold` |
| Category, Enum | `accuracy.content` and `nll.content` over the labels the model knows, `accuracy.all` over every one, `accuracy.top5` with `top=5`, and `targets.known`, `targets.unavailable` and `coverage.content` |
| Set | `accuracy.content` over every label of every set and `accuracy.set` over whole sets; `precision.content`, `recall.content` and `f1.content`, and `recall.all` and `f1.all` with the members it does not know; `coverage.content` and `coverage.set` |
| Hash | `accuracy.content`, the share of hashes whose bucket is named |
| Period | `mae.content.hour_of_day` and the like, in radians, for each part it reads |

A run can go by any of them: `rf.Checkpoint(keep="best", monitor=".churn/validate.auc.content")` ends with the epoch of
the highest AUROC. Which way is better is told by the name, unless `mode=` says it.

Each step tells the losses of the targets it asked for, how many labels each has learned, and how a Group's labels
spread over its groups: `.user/train.vocabulary.imbalance`, `majority_class` and `standard_deviation`.
`model.track(("/w", "validate", "rmse"), value)` records a metric of your own. At the steps in `snapshots=`, the model
predicts and validates with the weights so far while training goes on, so `on_step` can draw a learning curve:

```python
def step(metrics):
    if metrics["step"] in (0, 32, 128):
        model.track(("/w", "curve", "rmse"), rmse(model.predict(rows)))

model.fit(train, on_step=step, snapshots=(0, 32, 128))
```

## Coming from relflow 0.7

Declarations read as relflow 0.7's do, but a trained relflow 0.7 model does not come over: train it again here.

Many settings have shorter names. relflow 0.7's own are refused as any unknown name is:

| relflow 0.7 | Here |
| --- | --- |
| `d_model`, `n_heads`, `ffnx`, `n_groups` | `width`, `heads`, `expand`, `groups` |
| `mixer=rf.Transformer(n_layers=2)`, `mixer=None` | `layers=2`, `layers=0` |
| `reduction=rf.Attention(n_outputs=4)`, `reduction=rf.Mean()` | `outputs=4`, `reducer="mean"` |
| `Branch.chronological(...)`, `mixer=rf.Conv(n_blocks=4)` | `Branch.series(...)`, `mixer="convolution", layers=4` |
| `query=` on a field, a branch, `rf.Index` or the model | `source=`, in the same language |
| `max_epochs`, `max_steps`, `gradient_clip_val`, `accumulate_grad_batches`, `ckpt_path` | `epochs`, `steps`, `clip`, `accumulate`, `rf.Checkpoint(resume=True)` |
| `rf.EMA(decay)`, `rf.EarlyStopping`, `rf.RollbackCheckpoint` | `fit(average=)`, `rf.Checkpoint(patience=)`, `rf.Checkpoint(keep="best")` |
| `rf.where("address") == "/plan"` | `rf.get("/plan")` |
| `Category.vocabulary`, `Category.counts`, `Number.normalization` | `model.profiled.learned("/plan")` |
| `--max-queue-size`, `--max-batch-size` | `--queue`, and each request is answered by itself |

Differences on purpose:

| relflow 0.7 | Here |
| --- | --- |
| `ArrowDataModule`, `PolarsDataModule`, `DuckDBDataModule`, `SyntheticDataModule`, `rf.source` | `rf.Data`, which every method takes, or the data bare: files near or far, frames, Polars queries, Arrow data, functions that make records and `rf.Data.duckdb` |
| a data module's `sample`, `epoch_size` and `drop_last`, by stage | `sample` on the `rf.Data` given to `fit`, `validate` or `profile`: a float is a share of the rows, an int a number of them. An epoch's last batch is always read |
| processors attach to the data module, and again to the deployment | processors belong to the model |
| statistics grow during training | one pass measures the data first (`model.profile`, all of it or a sample), then they are fixed. Vocabularies start with the labels it read, and grow while training, as relflow 0.7's do |
| predictions in envelopes of state and content, labels as text | one column per target with `value`, `probability` and `present`, nested like the input, a label in the type of its column |
| a list the data lacks reads as empty, with a warning while training | an error, as a missing column is |
| `hurdle=`, on the main branch since 0.7, reads the values it names as missing, in inputs too, and leaves the state and the content to be combined | `hurdle=` gives them a state of their own, and keeps them as the answers they are: a prediction has the chance that a number is `cleared` of them, and is one of them where that is the likelier |
| each Category and Set has a table of vectors of its own | one table of labels for all of them: equal labels share a vector, whichever fields hold them |
| `strip=` and `cased=` on Category, Set and Enum | a processor trims or lowercases text |
| a Lightning checkpoint with pickled classes | one safetensors file. Loading runs no code but the imports it names |
| a data type spans a request, an encoding, an embedder, a decoder and a registration, in Python | one type, in Rust |
| `cross=True` mixes a record's fields through a rank-eight multiplicative residual, `Cross`, in place of attention between them | every record with more than one field passes through `Cross`; there is no setting, and no attention between fields |
| `rf.Text` runs a pretrained transformer, all-MiniLM-L6-v2, over every text | `rf.Text` splits text into the same WordPieces and weighs them by TF-IDF through a learned table that every `Text` field shares. It is far faster, and its rows start untrained |
| `rf.Duration` reads text as Arrow's C++ cast does, and `rf.Period` as numpy's `datetime64` does, or by a `strptime` `pattern` | both read ISO 8601 text alike, as Arrow's own cast from text does, and there is no `pattern` |

Training is not identical. The losses are the same in kind, but the state loss is a weighted mean for every type.
Reconstruction draws what it hides as relflow 0.7 does, but from random numbers of its own, so it matches relflow 0.7's
draws in distribution, not one by one. So do the windows a contrast cuts. A forecast draws nothing, and hides and asks
for the same values.

## Performance

These are times of earlier builds of 0.8, taken from 2026-12-16 to 20 beside relflow 0.7 on one Ryzen 9 7950X3D and one
RTX 3090. The code has become simpler since: on a card a pass over the training rows takes 0.85 to 1.13 times as long as
then, on the CPU a prediction 1.0 to 1.4 times, and training there three to four times.

### Serving

1,000 distinct requests per model over HTTP, one row each, from a client on the second hardware threads of the server's 8
cores. relflow 0.7 is served by its `exp/serving` branch (45b7b45): FastAPI, a batcher and
PyTorch.

| | flat | history | orders | wide |
| --- | --- | --- | --- | --- |
| Fields | 22 | 13, with a list of transactions | 11, with orders of items | 121 |
| **One connection**: p50, 0.7 → 0.8 | 9.63 → 0.141 ms | 11.1 → 0.266 ms | 15.1 → 0.369 ms | 35.8 → 0.388 ms |
| p99 | 11.3 → 0.160 ms | 13.5 → 0.602 ms | 20.9 → 1.30 ms | 39.1 → 0.425 ms |
| **32 connections**: requests/s | 1,014 → 34,969 | 535 → 10,349 | 301 → 6,280 | 290 → 7,803 |
| p99 | 37.4 → 3.59 ms | 81.8 → 6.33 ms | 132 → 10.5 ms | 120 → 6.79 ms |
| Start to first answer | 2.24 → 0.03 s | 2.25 → 0.04 s | 3.36 → 0.04 s | 2.28 → 0.06 s |
| Most memory held | 892 → 138 MB | 965 → 295 MB | 1,186 → 338 MB | 958 → 211 MB |

Most of the difference is overhead that 0.7 pays per request, whatever its size: Python, the batcher, and PyTorch's
dispatch over hundreds of small operations. Here a request costs what its tokens cost. Lists are never padded, so a
ragged request costs what its items cost. Attention over every token of a list takes over as lists grow: at 4,096
records of six fields both versions take half a second.

### Training on a card

The same recipe and seeds on [RelBench](https://relbench.stanford.edu) tasks, float32 here and bf16 mixed precision in
0.7. Seconds for a pass over the training rows, once passes had settled:

| | 0.8 | 0.7 |
| --- | --- | --- |
| rel-f1, driver-top3 | 3.6 to 4.4 | 9.6 to 11.4 |
| rel-event, user-ignore | 32 to 33 | 110 to 126 |
| rel-trial, study-outcome | 16 to 21 | 73 to 112 |

The passes of 0.7 shared the card with up to two other fits, and these ran alone, which flatters this side. A step of 64
rows takes the card about 23 ms and one of 512 rows 39 ms, so it gains with the rows a step holds.

A seed fixes what is drawn: the order of the rows, what a task hides and, on a single device, what dropout drops. It
does not fix the last digits of the weights, since threads add up the gradients of a large batch in the order they
finish. What a trained model predicts is the same on any number of cores.

## How it works

```
Arrow batch ─ data/frame.rs ─▶ levels: one per branch, with bounds and places ─ data/encode.rs ─▶ flat tokens per branch
      ─ model/network.rs ─▶ fields cross, records mix, a list reduces to tokens of its parent, bottom up
      ─ decoders ─▶ one vector per target cell ─ leaftypes/ ─▶ losses, or Arrow columns nested like the input
```

[ARCHITECTURE.md](ARCHITECTURE.md) follows a row through the code, says what each module holds and what the code's words
mean, and shows where to add a part.

Burn provides tensors, autodiff, and the backends of the CPU and of cards, and the layers are functions on its tensors.
Where that is not enough, code of our own steps in: some gradients, which keep less of a card's memory, attention over
lists on a card, and a few loops for predictions on the CPU. Each is tested against the same computation made of Burn's
operations, or against the CPU.

## What is missing

- Pretrained encoders from HuggingFace: text through a transformer (`rf.Text` reads weighted WordPieces), and
  `rf.Image`, `rf.Audio` and `rf.Video`.
- Wheels for macOS and Windows. 0.7 runs there.
- `rf.Quantile`, which is gone, and reductions other than attention pooling (`reduction=None`, answers).
- Embeddings of lists and fields: only the model's own summary is written. relflow 0.7 has no masking schedules
  either: its rates are fixed.
- Training across machines. Several devices share a step only within one process.
- More of a GPU. NVIDIA's cards alone have run it, through CUDA. Everything on a card is
  float32: there is no mixed precision, which relflow 0.7 trains in. A model's first fit on a card compiles kernels for
  minutes. At batches of 64 a small model trains less than twice as fast on the card as on 8 cores.
- Data types, mixers and reducers of your own from Python: they are written in Rust, and need a build of your own.
