# How the code works

relflow learns to predict fields of nested records. The Rust crate does the work: it reads Arrow data, trains and
predicts. The Python package declares models, hands their data over and says what went wrong. This page follows one row
through the code, says what its words mean, and shows where to add a part.

## The way of a row

While training, a row passes through these types, one after another:

| Type | In | Holds |
| --- | --- | --- |
| `Source` | `data/load.rs` | a connector's Arrow batches, after the processors' steps |
| `load::epoch` | `data/load.rs` | one pass over them: shuffled, cut into batches, and encoded on several threads |
| `Frame` | `data/frame.rs` | one batch as a `Level` for each branch: which records there are, which record holds each, and its position in its list. Values stay in Arrow |
| `Route` | `data/mask.rs` | for one leaf, which records are read, read as masked, or asked about |
| `Batch` | `data/encode.rs` | what each type made of its values (`Content`), the state of every cell, the truths, and where every token lies (`Layout`) |
| `Network` | `model/network.rs` | the layers. Its `loss` turns a batch and the weights into a `Loss` |
| `Step` | `model/step.rs` | the mean gradient of a step's batches, and their losses |
| `Run` | `model/train.rs` | the training loop: epochs and steps, what to save, and when to stop. It tells a `Listener` how it goes |

The network reads a row from its deepest lists up:

1. Each cell becomes a token: what its type embeds, plus a vector for the cell's state.
2. In each branch, `Cross` relates the fields of a record to each other, and the mixer relates the records of a list.
3. The reduction turns each list into a few summary tokens. The record that holds the list reads them beside its own.
4. Every target then asks its whole row, and the head of its type makes an answer of what it heard.
5. A target's loss has two parts: whether a value is there at all, and how far off the answer is.

A prediction takes the same way without truths. `Predictor` in `model/predict.rs` holds the network and its weights, and
each head writes its answers as Arrow columns, nested as the rows are.

Before any of this, a model needs a profile. `Profiler` in `data/profile.rs` reads the data once, and each field's type
learns what it wants to know, such as a mean or the labels there are. `BatchEncoder::new` then binds each field to its
settings and to what was learned of it.

## The modules, in order

Each module uses only those above it, which `tests/order.rs` checks.

| Module | Holds |
| --- | --- |
| `connect` | connectors: Parquet files, object stores, and anything else that gives Arrow batches |
| `query` | the path language of `source=` |
| `settings` | reading and checking a part's settings, and describing them to Python |
| `schema` | a model as declared, checked and flattened into branches and leaves, and the rules for hiding and asking |
| `tensors` | what lies between data and network: a type's content, its layers, bounds and positions |
| `nn` | the weights, the optimizer, the layers, and the functions on tensors they are made of (`nn/ops.rs`) |
| `leaftypes` | the data type contract, the thirteen types, and what they share (`helpers`) |
| `data` | from Arrow to batches |
| `model` | network, training, prediction, the model file, and changing a trained model |
| `serve` | predictions over HTTP |
| `python` | the bindings. The package itself is in `python/relflow` |

## The words

| Word | Means |
| --- | --- |
| row | one line of the data, and one prediction |
| record | one object in a list. The root holds one record for each row |
| branch | a list of records, as declared. In code a number: its index in `schema.branches`. The root is 0 |
| leaf | one typed value of a record, as declared. In code a number: its index in `schema.leaves` |
| node | a leaf, an index or a branch, as declared |
| field | a leaf as its type reads it: bound to its settings and to what a profile learned (`leaftypes::Field`) |
| target | a leaf that the model predicts, or reconstructs |
| cell | one leaf of one record, whether it holds a value or not |
| state | what a cell holds: a value, a null, a value hidden from the network, or one that means nothing to its type |
| token | one vector that the network mixes, for a cell or a summary |
| summary | the tokens that a list comes to, for the record that holds it to read |
| slot | where a leaf or a summary token comes among those of one record |
| position | where a record or a token comes in its list. A null record keeps its position |
| run | items that lie side by side, such as the tokens of one list. `Bounds` says where each of several runs begins |
| level | the records of one branch in one batch |
| content | what a type made of values, on the host. `Contents` is the same on a device |
| truth, answer | what a target was, and what the network says it is |
| label | a value that is one of many, such as a category |
| vocabulary | the labels one field admitted, in order, with their counts |
| lexicon | the labels of a table of vectors that several fields share |
| profile | what one pass over some data measured, for every leaf and every branch |
| layer | weights that a type asks for, with the handle that reads them |
| group | fields that one call embeds together, as their layers have the same shapes. (`rf.Group` is a data type) |
| mixer | what relates the tokens of one list |
| reduction | what turns a list into its summary. Python calls it a reducer |

## Where to add a part

**A data type** is three parts in a file of `leaftypes/`: its `Settings`, what a profile `Learned` of a field, and a
`Field` with its head. `leaftypes/boolean.rs` is a short one to start from. Add it to the list in `leaftypes/mod.rs` and
to `tests/conformance.rs`, and run `python -m relflow.generate` so that Python shows it. The conformance suite
takes it through everything a model does.

**A mixer or a reducer** is a name in the enum `Mixer` or `Reducer` in `schema/mod.rs`, and a type with `run`, which
computes, in `nn/mixer.rs` or `nn/reduction.rs`, where `build` picks it by that name.

**An operation** is a function on Burn's tensors in `nn/ops.rs`, so that every device computes it and autodiff gives its
gradient. Where one formula takes several of Burn's operations back together, it is a closure for `own_gradient` in
`nn/gradient.rs`, as the norm's is. Where Burn is slow on the CPU, predictions take a loop from `nn/cpu.rs` instead,
which needs no gradient. On a card, attention has kernels of its own: `nn/attention/card.rs` shows how Burn's backends
take such an extension. Its tests need a card: `cargo test --release --features serve,cuda --lib`. `--test memory` fills
one, to see that predictions still come where there is no room for a batch.

**A setting** is one field in the struct that holds it, such as `Fit` in `model/fit.rs`, with its limits and its doc
comment. Python reads its default, its checks and its help from there. A test in `tests/python/test_leaves.py` fails
until the Python method takes it too.

**A connector** says what its columns are, how many parts it has, and how to read one. See `connect/mod.rs`.

## What may surprise you

- **Weights can grow between two steps.** Training admits labels the profile did not hold. A batch is encoded against
  its own labels first, and `model/admit.rs` gives each a row before the batch runs, which may make a table larger.
- **A type sees the cells of several fields at once.** Fields whose layers have the same shapes run as one group. A type
  whose fields compute differently all the same says so in `Field::alike`.
- **Random choices repeat.** Each thing that is drawn has random numbers of its own, seeded by the run's seed, the
  epoch, the batch and what it is (`DrawKey::rng`), so it does not matter which thread draws first. Dropout takes its
  masks from the device's own numbers, which every step seeds. So they repeat too, but not over several devices.
- **The last digits are not fixed.** Predictions on the CPU let the compiler reorder sums, so another build of the same
  code may round otherwise. A card adds up gradients in the order its threads finish, so another run may. Predictions of
  one build and one file are the same on any number of cores.
- **A card may not get a tensor without rows.** Burn merges the operations on a card, a single row counting as any
  number of them, and then computes neither the operation on one row nor the one on none. `nn/ops.rs` says what to do
  instead.
- **Python's settings are Rust's.** Each struct of settings is read by serde, checked by garde and described by
  schemars, as a JSON Schema from which Python builds a class. `settings.pyi` and `leaves.pyi` are written from the same
  schemas. Change the structs, and generate the files again.
