# Changelog

What changed in each version of relflow since 0.7, newest first. Until 1.0, a new minor version may change the Python
API and the model file's format. What came before is in [relflow 0.7's
releases](https://github.com/relflow/relflow/releases).

## 0.8.0rc3, not released yet

- **Predictions are added to a file that is there.** `model.predict(data, into=...)` and `relflow predict --into` put
  their rows after its own, and refuse a file of another format or with other columns. The file only changes once every
  row is predicted, so a job that fails leaves it as it was.
- **Parquet holds every prediction.** Lists longer than their branch's `length`, and those with null records, were
  refused. Vectors inside of a branch are plain lists in Parquet, as pyarrow cannot read others that are null. CSV holds
  targets too, each answer in a column of its own, such as `churn.probability`.
- **Predicting long lists on a card** no longer fails where `batch_size` rows are too many for its memory. It halves them
  until they fit, and goes on with that many.
- **`fit` with more rows than a card has room for** trains fewer at once, as it was meant to. It could fail with "Memory
  location was never initialized" instead. A larger batch that it tried first no longer leaves memory behind, which could
  make the next one look too large.
- `rf.Data.remote` reads S3 with the keys and the region that `aws configure` saved where the environment has none, and
  says so at once if they come from a single sign-on, which it cannot use.
- **Serving** answers with status 500 where the server fails, as when a postprocessor raises, and logs the exception
  with its traceback. It answered 422 with the exception's text, and logged nothing.
- Models pickle, and `copy.deepcopy` makes one that trains by itself.
- A `Coordinates` target whose places are all the same trains. Its loss became NaN.
- The warning of labels that training read too little names their field, and saving a model warns of a processor that was
  written in the script or notebook that runs, as nothing else can import it.
- `THIRD-PARTY-NOTICES.txt` has four licenses that it lacked.

## 0.8.0rc2, 2026-12-28

- **Wheels for macOS on Apple silicon**, which train on the CPU, and **for Windows on x86-64**, which train on NVIDIA's
  cards and the CPU.
- A folder given by its address (`file://`) is read on Windows, and `relflow` writes UTF-8 to a pipe there.

## 0.8.0rc1, 2026-12-27

A release candidate of a relflow written anew in Rust, on [Burn](https://burn.dev). Encoding, the network, training and
serving are Rust, declaring models and writing processors is Python, and nothing of PyTorch or Lightning is needed.
`pip install relflow` keeps bringing 0.7 until 0.8.0 is out.

### What is different from 0.7

Models are declared alike, and the README's "Coming from relflow 0.7" lists every name that changed. What to expect:

- **Models that 0.7 saved do not load.** Train them again. A model is one safetensors file now, whose metadata holds
  what it learned of its data, and loading it runs no code but the imports it names.
- **Linux alone**, on x86-64 with NVIDIA's cards or without, and on 64-bit ARM without. No wheels for macOS and Windows.
- **Not here yet**: `rf.Image`, `rf.Audio` and `rf.Video`, text through a pretrained transformer, mixed precision,
  training across machines, and data types, mixers and reducers of your own from Python.
- **Not here on purpose**: `rf.Quantile`, jitter, attention between the fields of a record, and learning-rate schedules.
- **Settings** have shorter names, are checked where they are given, and an unknown one is an error that names the
  field.

### What it has

- **Data types**: Number, Category, Boolean, Duration, Vector, Coordinates, Hash, Enum, Ordinal, Group, Period, Set and
  Text, in records and lists of records at any depth. Every record of more than one field mixes its fields through
  `Cross`.
- **Labels.** Category, Set and Group learn their labels from the data, those their profile read first and the rest
  while training. Equal labels share one vector across all Categories and Sets of a model, while each field keeps its
  own labels in order and its own counts. Labels match to the letter: a processor trims or lowercases text.
- **Data.** `rf.Data`, or the data bare: local and remote files, Polars frames and queries, Arrow data, functions that
  make records, and DuckDB. Processors belong to the model and are saved with it.
- **Nested data.** `source=` reads a field, a branch's list or a model's record by path: members of structs, elements,
  slices and every element of lists, keys of maps, and records above. A cell its path does not reach is absent rather
  than null: nothing is learned from it.
- **Lists in time order.** `Branch.series()` reads each record of a list as one step that sees only those before it,
  through convolutions. `rf.forecast` tells the last records of a list from those before them and from what is known
  ahead, `rf.reconstruct` hides values and asks for them, and `rf.contrast` learns from lists alone.
- **Profiles.** `model.profile` measures data in one pass, all of it or a sample: the states of every field's cells, how
  long lists are, and a fingerprint of each type's values in a fixed size. `fit` binds the model to one, given or its
  own. `rf.Profile` saves, merges the profiles of shards, and scores how far each field moved from another profile.
- **Predictions.** A Polars frame with a column for each target, nested like the input, whose labels have the type of
  their column. The `probability` of a Boolean is how likely `True` is. `embed=True` adds a vector for each row.
- **Hurdles.** `rf.Number(predict=True, hurdle=0)` tells a value that a number piles up at, or several, from the rest:
  the prediction says how likely the number is to be `cleared` of them, and is exactly one of them where that is at
  least as likely as not.
- **Training.** AdamW at a constant rate, a moving average of the weights, `rf.Checkpoint` for what a run saves,
  resumes, keeps and stops at, several devices in one process, batches added up before a step, and Jacobian descent over
  the objectives. A line in the terminal or the notebook says how far a run is, and the `relflow` logger tells each
  epoch. The same seed draws the same.
- **Metrics.** `validate`, `test` and every epoch's report measure each target in one pass by what suits its type:
  errors in its own units or in metres, AUROC, accuracies, precision and recall, coverage. `rf.Checkpoint(monitor=)`
  goes by any of them.
- **Changing a trained model.** `select`, `update`, `extend`, `delete`, `reset` and `override`, by address,
  `rf.get("/plan")`, or by predicates over the model's nodes. What stays keeps its weights.
- **A GPU.** Models use the first of NVIDIA's cards they find. Compiled kernels are kept between processes, `fit` finds
  how many rows a card trains at once unless given `accumulate`, and running out of the card's memory is a `MemoryError`
  that the process survives.
- **Serving.** `model.serve` and `relflow serve`: JSON and Arrow IPC over HTTP, with OpenAPI 3.1 and a docs page that
  needs nothing from the internet. `relflow inspect` and `relflow predict` show a model and predict from files.
