"""Models: declare a record, train on it, predict from it."""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
import polars as pl
import pyarrow as pa
from rich.jupyter import JupyterMixin

from relflow import mutate, native, presets, process, show, tasks, template, track, training, vocabulary
from relflow.data import Data, opened, outputs, taken
from relflow.fields import check_fields, check_shape, chosen, lift, members
from relflow.given import check, dumps
from relflow.mutate import Node, NodeSelector
from relflow.process import Processor
from relflow.profile import Profile
from relflow.serve import Server, report
from relflow.tasks import Hide, Task

if TYPE_CHECKING:
    from relflow.data import Bare

__all__ = ["Masks", "Model", "load"]


@dataclasses.dataclass(frozen=True)
class Masks:
    """Where one leaf's values went in an encoded batch, each a Boolean array with an axis for the rows, the
    root's single record, then the longest list at each depth down to the leaf. Places without a record are
    False everywhere."""

    present: np.ndarray
    """A token stands for the value in the encoder."""
    visible: np.ndarray
    """The encoder reads the value as it is. Present values that are not visible read as masked."""
    trainable: np.ndarray
    """The model is scored at the value while learning."""
    inferred: np.ndarray
    """A prediction is asked for the value."""


INFERENCE = "inference"
"""What a model is busy with while it predicts or encodes."""

logger = logging.getLogger("relflow")

WARNED: set[str] = set()
"""The warnings of unbounded lists, and of processors that only this script can import, that this process has given."""


class Model(JupyterMixin):
    """A kind of record, and the network built from it.

    Declare the record as a class, or pass its fields directly::

        class Customer(rf.Model):
            age = rf.Number
            plan = rf.Category
            orders = rf.Branch(amount=rf.Number, channel=rf.Category, length=32)
            churn = rf.Boolean(predict=True)

        model = Customer(preset="small")
        model.fit("customers/train/*.parquet", validate="customers/valid/*.parquet")
        model.predict("customers/new.parquet", into="churn.parquet", retain=["customer_id"])
        model.save("churn.rf")

    ``model["orders/amount"]`` is the field at an address, with its settings to read. Functions decorated with
    ``rf.preprocess`` and ``rf.postprocess`` inside the class run around the network wherever the model does.
    """

    def __init__(
        self,
        *,
        preset: str | presets.Preset = "small",
        source: str | None = None,
        width: int | None = None,
        layers: int | None = None,
        outputs: int | None = None,
        heads: int | None = None,
        expand: int | None = None,
        dropout: float | None = None,
        mixer: str | None = None,
        reducer: str | None = None,
        fieldwise: bool | None = None,
        preprocess: Processor | Iterable[Processor] = (),
        postprocess: Processor | Iterable[Processor] = (),
        hide: Hide = (),
        task: Task | tuple[Task, ...] | None = None,
        embed: bool = False,
        fields: Mapping[str, Any] | None = None,
        **more: Any,
    ) -> None:
        """Build an untrained model.

        The settings from ``layers`` to ``fieldwise`` shape the model's own record, as those of an ``rf.Branch`` shape a
        list. ``None`` leaves one of them, or ``width``, to the preset.

        Args:
            preset: Defaults for the shape of the network and for training.
            source: The object of each row to read instead of the row itself: a path, such as ``payload``. A row without
                one is predicted as null, and nothing is learned of it.
            width: Width of every token.
            layers: How many times the record's fields and lists read each other. 0 is no mixer: they stay apart.
            outputs: How many tokens the record becomes, for its predictions to be made from.
            heads: Heads of the attention that does either.
            expand: Hidden width of the feed-forward, as a multiple of the model's width.
            dropout: Share of values zeroed while training, in what each layer adds.
            mixer: How they read each other: ``"transformer"``, or another mixer of an ``rf.Branch``.
            reducer: How the record becomes tokens: ``"attention"`` or ``"mean"``.
            fieldwise: ``False`` pools the record's fields and lists into one token, which its targets are read from.
            preprocess: Steps that run before the model reads rows, after those of the class.
            postprocess: Steps that run on predictions, after those of the class.
            hide: Inputs to hide while training, in every field: a share of records, a Boolean column
                that marks them, or several.
            task: What the model learns about its fields besides targets: ``rf.reconstruct(...)``.
            embed: Write the model's representation of every row beside its predictions, in a column
                called ``embedding``.
            fields: Fields whose names clash with these arguments.
            more: Fields, in addition to those of the class.
        """
        kind = type(self)
        self.preset = presets.find(preset)
        self.fields = members(kind) | check_fields({**(fields or {}), **more}, kind.__name__)
        width = self.preset.width if width is None else width
        shape = chosen(
            layers=layers,
            outputs=outputs,
            heads=heads,
            expand=expand,
            dropout=dropout,
            mixer=mixer,
            reducer=reducer,
            fieldwise=fieldwise,
        )
        check_shape(kind.__name__, **shape, source=source, width=width, embed=embed)
        declared = [
            item for owner in reversed(kind.__mro__) for item in vars(owner).values() if isinstance(item, Processor)
        ]
        own = {stage: [item for item in declared if item.stage == stage] for stage in ("preprocess", "postprocess")}
        self.preprocess = process.settle([*own["preprocess"], *process.settle(preprocess, "preprocess")], "preprocess")
        self.postprocess = process.settle(
            [*own["postprocess"], *process.settle(postprocess, "postprocess")], "postprocess"
        )
        declaration = {
            "name": kind.__name__,
            "width": width,
            "fields": [node.describe(name, self.preset) for name, node in self.fields.items()],
            "shape": dataclasses.asdict(self.preset.root.override(shape, kind.__name__)),
            "decoder": dataclasses.asdict(self.preset.decoder),
        }
        if source is not None:
            declaration["source"] = source
        if (declared := tasks.policy(kind.__name__, hide, 0.0, task, embed)) is not None:
            declaration["policy"] = declared
        self.native = native.Model(json.dumps(declaration))
        self._warn_unbounded()
        self.predictors: dict[str, native.Predictor] = {}
        # The report of every epoch of the last fit.
        self.history: list[dict[str, Any]] = []
        # The relflow version that last trained the model: the one that made it until it trains, and the one
        # that saved it when loaded. Serving sends it.
        self.version: str | None = native.__version__

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        lift(cls)
        # A processor stays on the class, where a saved model finds it again, so it cannot have a method's name.
        for name, value in vars(cls).items():
            if isinstance(value, Processor) and hasattr(Model, name):
                raise TypeError(
                    f"{value.stage} '{name}' in {cls.__name__} has the name of a method of every model. Rename it"
                )

    @classmethod
    def from_yaml(cls, path: str | Path, /, **overrides: Any) -> Self:
        """Build an untrained model from a YAML template.

        The template is one mapping: the model's options, and its fields under ``fields``, each a
        mapping of its ``type`` and options. ``relflow.template`` says what it holds::

            preset: small
            fields:
              age: {type: number}
              churn: {type: boolean, predict: true}

        Args:
            path: The template.
            overrides: Options that replace the template's, such as ``preset`` or ``width``.
        """
        given = template.read(path, overrides)
        try:
            return cls(**given)
        except (TypeError, ValueError) as error:
            raise ValueError(f"model template {path}: {error}") from error

    def _warn_unbounded(self) -> None:
        """Warn of the lists with no ``length`` that hold a field the model reads, when a model is made, changed or
        loaded: while serving, untrusted rows decide how many records their batches hold. A process warns of the same
        lists once, however often it loads them. The record's ``component`` is ``"model"`` and its ``branches`` their
        addresses."""
        if (found := self.native.unbounded()) is not None and found[0] not in WARNED:
            said, branches = found
            WARNED.add(said)
            logger.warning(said, extra={"component": "model", "branches": tuple(branches)})

    def __rich__(self) -> Any:
        return show.record(json.loads(self.native.declaration), not self.native.ready)

    def __repr__(self) -> str:
        return show.plain(self)

    def __getitem__(self, address: str) -> Node:
        """The field, branch or index at an address, such as ``model["plan"]`` or ``model["orders/amount"]``, as
        ``select`` gives it: with its settings to read. ``update`` changes them."""
        return mutate.Tree(self).at(address)

    # Fields are found by address, so a model is no sequence: `in` and `for` say so rather than ask for number 0.
    __iter__ = None

    @property
    def targets(self) -> list[str]:
        """Addresses of the fields the model predicts."""
        return [address for address, _, _, predict in self.native.leaves() if predict]

    @property
    def objectives(self) -> list[str]:
        """Addresses of what the model learns: its targets, the fields a task reconstructs or forecasts, and the
        branches whose records it contrasts."""
        return self.native.objectives()

    def _connect(self, data: Data | Bare, method: str) -> native.Source:
        """The data ``method`` reads, opened afresh, its rows passing through the model's preprocessors."""
        return opened(data, method).through([(step.batch, step.fields) for step in self.preprocess])

    def profile(self, data: Data | Bare, *, seed: int = 0) -> Profile:
        """Measure data: how many values each field holds, how they spread, which labels there are, and how
        long lists are. The model does not change.

        The profile is a fingerprint of the data: ``fit(profile=...)`` binds the model to it instead of
        measuring its training data, and ``drift`` compares it with the profile of other data, such as
        the one a trained model holds, ``model.profiled``.

        Args:
            data: An ``rf.Data``, or data it reads. Its ``sample`` says how much of it to read, in its
                order: a share of the rows, or the first so many.
            seed: Decides the rows a share reads.
        """
        check("pass", "profile", seed=seed)
        return Profile(self.native.profile(self._connect(data, "profile"), taken(data), seed))

    def _adopt(self, profile: Profile, seed: int = 0) -> None:
        """Bind the model to a profile of its fields, as ``fit(profile=...)`` does first, and start its weights
        over from ``seed``. Labels the profile did not read are learned while training, as they come."""
        self.native.adopt(profile.native, seed)
        self.predictors.clear()

    @property
    def profiled(self) -> Profile | None:
        """The profile the model is bound to, with the labels training learned since, or None before it has
        seen data. Saving the model, or a checkpoint of its training, keeps it."""
        found = self.native.profiled()
        return None if found is None else Profile(found)

    def encode(
        self,
        data: Data | Bare,
        *,
        strata: Literal["train", "validate", "test", "predict"] = "predict",
        seed: int = 0,
        epoch: int = 0,
    ) -> dict[str, Masks]:
        """Encode rows in their order, to see which of their values the model would hide, drop and ask about, and
        for training, for what encoding leaves behind.

        For ``strata="train"``, every Category, Set and Group admits the labels it has not seen, in the
        order they come, and counts them all, and its tables grow to hold them, as a training step would
        before it runs. A model that has measured no data profiles the rows instead, which admits and
        counts every label they hold. Other strata only look labels up and change nothing. Preprocessors
        run first.

        Training draws again in every epoch. Validation and tests draw the same values in every epoch,
        and predictions draw nothing at random.

        Args:
            data: An ``rf.Data``, or data it reads, all of which is read into memory.
            strata: Which pass to encode for.
            seed: The seed of training. It also decides where new rows start, for types whose rows
                start at random.
            epoch: The epoch to draw for.

        Returns:
            The masks of every leaf, by address.
        """
        check("pass", "encode", strata=strata, seed=seed, epoch=epoch)
        table = pa.table(opened(data, "encode"))
        with mutate.loop(self, INFERENCE):
            if strata == "train":
                self.native.encode(self._connect(table, "encode"), True, seed)
                self.predictors.clear()
            batch = pa.RecordBatch.from_struct_array(table.to_struct_array().combine_chunks())
            for step in self.preprocess:
                batch = step.batch(batch)
            routes = self.native.routes(batch, strata, seed, epoch)
        found: dict[str, Masks] = {}
        for address, lengths, coordinates, flags in routes:
            places = tuple(np.asarray(axis, dtype=np.int64) for axis in coordinates)
            arrays = []
            for values in flags:
                dense = np.zeros(lengths, dtype=bool)
                dense[places] = np.asarray(values, dtype=bool)
                # The root has an axis of its own, of one record.
                arrays.append(np.expand_dims(dense, 1))
            found[address] = Masks(*arrays)
        return found

    def fit(
        self,
        train: Data | Bare,
        validate: Data | Bare | None = None,
        *,
        profile: Profile | None = None,
        preset: str | presets.Preset | presets.Training | None = None,
        epochs: int | None = None,
        steps: int | None = None,
        batch_size: int | None = None,
        accumulate: int | None = None,
        shuffle: int | None = None,
        seed: int = 0,
        learning_rate: float | None = None,
        weight_decay: float | None = None,
        clip: float | None = None,
        average: float | None = None,
        jacobian: bool = False,
        betas: tuple[float, float] | None = None,
        eps: float | None = None,
        decay_bias: bool | None = None,
        decay_1d: bool | None = None,
        no_decay: tuple[str, ...] | None = None,
        optimizer: training.AdamW | None = None,
        device: str = "auto",
        devices: int | Sequence[str] | None = None,
        workers: int | None = None,
        on_step: Callable[[dict[str, Any]], bool | None] | None = None,
        on_epoch: Callable[[dict[str, Any]], bool | None] | None = None,
        callbacks: Sequence[Any] = (),
        snapshots: Iterable[int] = (),
        log: str | Path | None = None,
        checkpoint: training.Checkpoint | None = None,
    ) -> Profile:
        """Train the model. Settings left out come from its preset.

        A model that has measured no data profiles ``train`` first, reading as much of it as an epoch does,
        as ``profile`` would. Given a ``profile``, the model binds to it instead, starting its weights over,
        and reads no data to measure. Labels the profile did not read are learned while training, as they
        come.

        In a terminal or a notebook a line says how far the run is, and the ``relflow`` logger tells every
        epoch at INFO. Setting that logger's level above INFO turns off both. The report of every epoch is kept in
        ``model.history``, and every step can be followed too: ``on_step`` gets its metrics, and ``log`` appends
        them to a JSON lines file, with a line for every epoch::

            def step(metrics):
                if metrics["step"] in (32, 128):
                    model.track(("/w", "validate", "rmse"), rmse(model.predict(rows)))

            model.fit(train, on_step=step, snapshots=(0, 32, 128), log="run.jsonl")

        At the steps in ``snapshots``, the model predicts from the averaged weights so far, without stopping
        training, so ``on_step`` can measure them. Step 0 comes before the first step and has only ``step`` and
        ``epoch``.

        Args:
            train: An ``rf.Data``, or data it reads. Its ``sample`` says how much of it an epoch reads,
                and the profile before the first.
            validate: Data to score after every epoch, as ``train`` is given.
            profile: A profile of the training data, from ``model.profile`` or ``rf.Profile.load``, to bind the
                model to instead of measuring.
            preset: The recipe of this run: a ``Training``, or that of a ``Preset`` or of a registered preset's
                name. It replaces the model's own preset's for this run. Settings given here win.

            epochs: Passes over the training data.
            steps: Most optimizer steps in all.
            batch_size: Rows per step.
            accumulate: Batches each device adds up before a step, each of ``batch_size`` rows. Left
                out, a fit on a card finds how many rows it trains at once. It reads the first 65,536
                rows its first epoch will draw, trains two steps on the heaviest batch among them, and
                halves the rows while they take more than 80% of the card's memory, down to 8. It then
                adds up the halves to ``batch_size`` rows a step, and logs what it found.
            shuffle: Rows each training row is shuffled among. 0 keeps the source's order.
            seed: Decides the starting weights and the order of rows.

            learning_rate: Step size of AdamW.
            weight_decay: Decay of linear weights.
            clip: Largest norm of all gradients together. 0 leaves them as they are.
            average: How slowly the running average of the weights forgets. Predictions use it.
            jacobian: Weigh the gradients of the targets with UPGrad, so that no step works against any
                of them. Each step costs a pass per target in the batch.
            betas: How slowly AdamW's two moments forget.
            eps: What AdamW adds to the root of its second moment.
            decay_bias: Decay biases too.
            decay_1d: Decay other weights of one dimension, such as gains, too.
            no_decay: Weights whose names hold any of these never decay. ``("norm",)`` by default.
            optimizer: ``rf.adamw(...)``, instead of the AdamW settings here.

            device: ``cpu`` or ``cuda:0``. ``auto`` is the card where this build can use one and finds one, and
                the CPU elsewhere.
            devices: How many devices of the kind of ``device``, or their names, to share each step.
                Each takes ``batch_size`` rows, and their gradients are averaged.
            workers: Threads that turn rows into what the model reads. A quarter of the cores, up to 4, by default.

            on_step: Called with each step's metrics. Training stops if it returns False.
            on_epoch: Called with each epoch's report. Training stops if it returns False.
            callbacks: ``rf.Callback`` objects, which hear of the start, every step, epoch and checkpoint, and the end.
            snapshots: Steps at which the model predicts from the weights so far, inside ``on_step``.
            log: A JSON lines file to append every step's and every epoch's metrics to.
            checkpoint: ``rf.Checkpoint(...)``: where to save the run and resume it, which weights it ends with, and
                when it stops early. Without one it runs every epoch, keeps its last weights and writes no file.

        Returns:
            The profile the model is bound to, with the labels training learned: ``model.profiled``.
            ``model.history`` holds the report of every epoch: ``epoch``, ``steps``, ``rows``, ``seconds``,
            ``loss``, ``validation``, ``learning_rate``, and ``metrics``, which has what ``validate`` would measure
            of every target then, by the same names.

        Raises:
            MemoryError: The card ran out of memory. Its notes say how many rows it was training at
                once, and the ``batch_size`` and ``accumulate`` that train half as many. The model is as it
                was before the fit, and the process can fit again.
        """
        rule = {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "betas": betas,
            "eps": eps,
            "decay_bias": decay_bias,
            "decay_1d": decay_1d,
            "no_decay": no_decay,
        }
        if optimizer is not None:
            if own := [name for name, value in rule.items() if value is not None]:
                raise ValueError(f"fit got optimizer= and {own[0]}=. Give the optimizer's settings in one place")
            rule = dataclasses.asdict(optimizer)
        given = {
            "epochs": epochs,
            "steps": steps,
            "batch_size": batch_size,
            "accumulate": accumulate,
            "shuffle": shuffle,
            "seed": seed,
            "clip": clip,
            "average": average,
            "jacobian": jacobian,
            "workers": workers,
            **rule,
        }
        recipe = self.preset.training if preset is None else presets.recipe(preset)
        settings = dataclasses.asdict(recipe) | {name: value for name, value in given.items() if value is not None}
        check("training", "fit", **settings)
        for name, value in (("on_step", on_step), ("on_epoch", on_epoch)):
            if value is not None and not callable(value):
                raise TypeError(f"fit: {name} must be a function, got {value!r}")
        for name, value, kind in (("profile", profile, Profile), ("checkpoint", checkpoint, training.Checkpoint)):
            if value is not None and not isinstance(value, kind):
                raise TypeError(f"fit: {name} must be an rf.{kind.__name__}, got {value!r}")
        names = training.devices(training.settle(device), devices)
        # A checkpoint holds the profile its run is bound to.
        if profile is not None and not (checkpoint and checkpoint.resumes()):
            self._adopt(profile, seed)
        self.history = []
        listeners = {"on_step": on_step, "on_epoch": on_epoch, "callbacks": callbacks}
        run = training.Run(self, settings, names, **listeners, snapshots=snapshots, log=log)
        run.call("on_start", settings | {"steps": steps, "devices": names})
        with mutate.loop(self, "train"), run.going():
            self.native.fit(
                self._connect(train, "fit"),
                None if validate is None else self._connect(validate, "fit"),
                run,
                settings=dumps(settings),
                devices=names,
                checkpoint=None if checkpoint is None else dumps(dataclasses.asdict(checkpoint)),
                extra="" if checkpoint is None else json.dumps(self._extra()),
                reads=(taken(train), taken(validate)),
                measured=run.measured,
                snapshots=run.snapshots,
            )
        self.predictors.clear()
        # The model's weights are this version's work now.
        self.version = native.__version__
        run.call("on_end", self.history)
        found = self.profiled
        assert found is not None
        return found

    def track(
        self,
        names: tuple[Any, ...],
        /,
        value: float,
        *,
        on_step: bool | None = None,
        on_epoch: bool | None = None,
        rows: int | None = None,
    ) -> float:
        """Record a metric under a dotted address group, and return it.

        ``("/w", "validate", "rmse")`` is recorded as ``.w/validate.rmse``. While ``fit`` runs, a metric
        goes to the step being told, and with ``on_epoch=True`` into the epoch's mean, weighted by
        ``rows`` or else the batch size. Otherwise it is kept in ``model.tracked``.
        """
        key = track.name(names)
        value = float(value)
        if self._run is None:
            vars(self).setdefault("tracked", {})[key] = value
        else:
            self._run.track(key, value, on_step=on_step is not False, on_epoch=bool(on_epoch), rows=rows)
        return value

    def validate(
        self, data: Data | Bare, *, batch_size: int = 256, device: str = "auto", seed: int = 0
    ) -> dict[str, float]:
        """Losses and every type's metrics over held-out rows, by name.

        ``loss/validate`` is the mean loss over rows. Each target, and each field a task reconstructs, has its losses
        and its type's metrics over the cells the pass scores, such as ``.spend/validate.rmse.content``: errors in
        its units, accuracies, or AUROC. Tasks choose the same values from ``seed`` every time. See
        ``relflow.track`` for every name.

        ``data`` is an ``rf.Data``, data it reads, or records in a list, typed as in training. Its
        ``sample`` says how much of it to read, drawn from ``seed``.
        """
        return self._measure(data, "validate", batch_size, device, seed)

    def test(
        self, data: Data | Bare, *, batch_size: int = 256, device: str = "auto", seed: int = 0
    ) -> dict[str, float]:
        """As ``validate``, over all of the data, with metrics named for ``test``."""
        return self._measure(data, "test", batch_size, device, seed)

    def _measure(self, data: Data | Bare, strata: str, batch_size: int, device: str, seed: int = 0) -> dict[str, float]:
        """What ``validate`` and ``test`` share: metrics over ``data``, named for ``strata``, also kept in
        ``model.tracked``."""
        check("pass", strata, batch_size=batch_size, seed=seed)
        if isinstance(data, list) and data and isinstance(data[0], Mapping):
            data = pa.Table.from_pylist(data, self._request(data, self.native.columns()))
        source = self._connect(data, strata)
        with mutate.loop(self, strata):
            vocabulary.sparse(self, strata)
            given = {"strata": strata, "seed": seed, "sample": taken(data)}
            if self._snapshot is not None:
                found = self._snapshot.evaluate(source, batch_size, **given)
            else:
                found = self.native.evaluate(source, batch_size, training.settle(device), **given)
        vars(self).setdefault("tracked", {}).update(found)
        return found

    def _extra(self) -> dict[str, Any]:
        """What a saved model keeps for Python: its processors, training defaults and branch defaults."""
        for step in (*self.preprocess, *self.postprocess):
            said = (
                f"the model names its {step.stage} '{step.name}' as one of the script or notebook that runs now, so it "
                "loads nowhere else. Move the function to a module"
            )
            if step.function.__module__ == "__main__" and said not in WARNED:
                WARNED.add(said)
                logger.warning(said, extra={"component": "model", "processor": step.name})
        return {
            "preprocess": [step.reference() for step in self.preprocess],
            "postprocess": [step.reference() for step in self.postprocess],
            "training": dataclasses.asdict(self.preset.training),
            "branch": dataclasses.asdict(self.preset.branch),
        }

    _run: training.Run | None = None
    """The ``fit`` that trains the model now."""
    _snapshot: native.Predictor | None = None
    """The weights so far, while ``fit`` tells ``on_step`` of a step in ``snapshots``: what predicts then, on any device."""

    def _predictor(self, device: str = "cpu") -> native.Predictor:
        if self._snapshot is not None:
            return self._snapshot
        if device not in self.predictors:
            self.predictors[device] = self.native.predictor(device)
        return self.predictors[device]

    def predict(
        self,
        data: Data | Bare,
        *,
        into: str | Path | None = None,
        retain: Sequence[str] | Mapping[str, str] = (),
        batch_size: int = 1024,
        errors: Literal["raise", "column"] = "raise",
        device: str = "auto",
    ) -> pl.DataFrame | None:
        """Predict every target of every row.

        Args:
            data: An ``rf.Data``, data it reads, or records in a list, typed as in training.
            into: Write predictions to this file as they are made, instead of returning them: Parquet, Arrow IPC, JSON
                lines or CSV, as its suffix says. CSV holds no lists, and each answer of a target gets a column of its
                own there. A file that is there gets them after its own rows, and one of other columns is refused. A
                call that fails leaves it as it was.
            retain: Columns to carry along, or a mapping from new names to columns.
            batch_size: Most rows to predict at once. A card without room for so many predicts fewer at once.
            errors: What to do about a row with a value its field cannot read. ``raise`` fails.
                ``column`` predicts it as if the value were unreadable, and says what was wrong in a
                column called ``error``.
            device: ``cpu`` or ``cuda:0``. ``auto`` is the card where this build can use one and finds one, and
                the CPU elsewhere.

        Returns:
            A Polars frame of one row per input row: retained columns, then a struct per target with what its type
            predicts and ``present``, the probability that there is a value at all. Targets in a branch are
            nested like their records. A field a task reconstructs also says in ``inferred`` whether
            the task asked about the value. A model with ``embed=True`` adds ``embedding``.

        Raises:
            MemoryError: The card has no room for a single row. A shorter ``length`` of a branch takes less.
        """
        check("pass", "predict", batch_size=batch_size, errors=errors)
        device = training.settle(device)
        retained = retaining("predict", retain, self._predictor(device))
        with mutate.loop(self, INFERENCE):
            tables = self._stream(data, retained, batch_size, errors, device)
            if into is None:
                return pl.from_arrow(pa.concat_tables(tables, promote_options="permissive"))
            outputs.write(tables, into)
        return None

    def _stream(
        self, data: Data | Bare, retained: dict[str, str], rows: int, errors: str, device: str
    ) -> Iterator[pa.Table]:
        """Predictions as they are made, postprocessed: one table at least, even of no rows."""
        if isinstance(data, list) and data and isinstance(data[0], Mapping):
            # The columns seen in training settle what an empty list or a missing value is.
            data = pa.Table.from_pylist(data, self._request(data, self.native.columns()))
        done, found = 0, False
        for held, predicted, faults in self._batches(data, list(retained.values()), rows, device):
            if faults and errors == "raise":
                row, why = faults[0]
                more = f" ({len(faults)} bad values in all)" if len(faults) > 1 else ""
                raise ValueError(f"row {done + row}: {why}{more}. Use errors='column' to predict the other rows")
            table = pa.Table.from_arrays([*held.columns, *predicted.columns], [*retained, *predicted.schema.names])
            for step in self.postprocess:
                table = step.run(table)
                if table.num_rows != predicted.num_rows:
                    raise ValueError(
                        f"postprocess '{step.name}' returned {table.num_rows} rows for {predicted.num_rows}"
                    )
            if errors == "column":
                said: list[str | None] = [None] * table.num_rows
                for row, why in reversed(faults):
                    said[row] = why
                table = table.append_column("error", pa.array(said, pa.string()))
            done, found = done + predicted.num_rows, True
            yield table
        if not found:
            # Data without a row: predict none of them, so that there are still the columns of predictions.
            empty = pa.Table.from_batches([], schema=opened(data, "predict").schema())
            yield from self._stream(empty, retained, rows, errors, device)

    def _batches(
        self, data: Data | Bare, retained: list[str], rows: int, device: str
    ) -> Iterator[tuple[pa.RecordBatch, pa.RecordBatch, list[tuple[int, str]]]]:
        """Retained columns, predictions and what was wrong, a batch at a time."""
        predictor = self._predictor(device)
        if not isinstance(data, pa.Table | pa.RecordBatch) or data.num_rows > rows:
            yield from predictor.stream(self._connect(data, "predict"), retained, rows)
            return
        # A few rows in memory are done before reader threads would have started.
        batch = (
            data
            if isinstance(data, pa.RecordBatch)
            else pa.RecordBatch.from_struct_array(data.to_struct_array().combine_chunks())
        )
        for step in self.preprocess:
            batch = step.batch(batch)
        if missing := [name for name in retained if name not in batch.schema.names]:
            raise ValueError(
                f"there is no column '{missing[0]}' to retain. The data has: {', '.join(batch.schema.names)}"
            )
        yield batch.select(retained), *predictor.run(batch)

    def serve(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        *,
        threads: int | None = None,
        retain: Sequence[str] | Mapping[str, str] = (),
        queue: int = 1024,
        strict: bool = False,
    ) -> Server:
        """Answer requests over HTTP, in Rust, with the model as it is now.

        Preprocessors and postprocessors run on every request as they did in training::

            with model.serve(port=0) as server:
                httpx.post(f"{server.url}/predict", json={"age": 41, "orders": [{"amount": 12.5}]})

            model.serve(host="0.0.0.0").wait()

        Args:
            host: Address to listen on. The default only takes requests from this machine.
            port: 0 takes any free port.
            threads: Requests the model answers at once, each on a thread. One per core by default.
            retain: Columns of the request to carry along, or a mapping from new names to columns.
            queue: Most requests waiting before new ones are turned away with status 503.
            strict: Refuse JSON names that are no columns instead of ignoring them.
        """
        retained = retaining("serve", retain, self._predictor())
        given = {"host": host, "port": port, "threads": threads, "queue": queue}
        check("serve", "serve", **given, strict=strict)
        before, after = ([step.batch for step in steps] for steps in (self.preprocess, self.postprocess))
        settings = {"threads": threads, "queue": queue, "strict": strict}
        address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        steps = {"before": before, "after": after, "retain": list(retained.items()), "report": report}
        held = native.Server(
            self._predictor(), self.native.columns(), address=address, **steps, **settings, version=self.version
        )
        return Server(held)

    def _request(self, rows: list[Mapping[str, Any]], columns: pa.Schema) -> pa.Schema:
        """Types of plain rows: as in training where a column is known, else inferred."""
        names = {name: None for row in rows for name in row}
        inferred = pa.Table.from_pylist(
            [{name: row.get(name) for name in names if name not in columns.names} for row in rows]
        )
        return pa.schema([*columns, *inferred.schema])

    def weights(self) -> dict[str, np.ndarray]:
        """Every weight by name."""
        return {name: np.asarray(values).reshape(shape) for name, (shape, values) in self.native.weights().items()}

    def restore(self, weights: Mapping[str, np.ndarray], *, partial: bool = False) -> None:
        """Overwrite weights by name. Unless ``partial``, every weight has to be given."""
        flat = {
            name: (list(value.shape), pa.array(np.ascontiguousarray(value, np.float32).ravel()))
            for name, value in weights.items()
        }
        self.native.restore(flat, partial)
        self.predictors.clear()

    def select(self, *predicates: NodeSelector, include_root: bool = True) -> list[Node]:
        """The nodes of the record that pass every predicate, the root first, each before its children.

        Predicates are ``rf.get(...)`` tests, ``rf.predicate(...)`` functions or plain functions of a
        node, combined with ``&``, ``|`` and ``~``::

            model.select(rf.get("type") == "number", include_root=False)
            model.select(rf.get("predict") | rf.get("address").matches("^/orders"))

        An address that no node has raises KeyError, here and in the methods below.
        """
        return mutate.select(self, *predicates, include_root=include_root)

    def update(self, *predicates: NodeSelector, strict: bool = True, include_root: bool = True, **values: Any) -> None:
        """Change settings of the selected nodes, keeping what the model learned where it still fits::

            model.update(rf.get("/plan"), active=False)

        ``active=False`` stops the model reading or predicting a leaf, and keeps what it learned for
        ``active=True``. A setting that changes the shape of a weight starts that weight over.

        Args:
            predicates: Which nodes to change. One at least has to match.
            strict: Fail if a selected node has no such setting. Otherwise change those that have it,
                and fail only if none has.
            include_root: Whether the root may be selected.
            values: Settings and their new values, as the fields take them.
        """
        mutate.update(self, *predicates, strict=strict, include_root=include_root, **values)

    def extend(
        self,
        *predicates: NodeSelector,
        fields: Mapping[str, Any] | None = None,
        include_root: bool = True,
        **children: Any,
    ) -> None:
        """Add fields, targets or branches to the one selected branch, after its own::

            model.extend(rf.get("/"), w=rf.Number(predict=True))

        The rest of the model keeps what it learned. The new nodes start as at the start of training: their
        weights are drawn from the generator that ``rf.seed`` sets, and training measures the data for them
        before it starts.
        """
        mutate.extend(self, *predicates, fields=fields, include_root=include_root, **children)

    def delete(self, *predicates: NodeSelector, include_root: bool = False) -> None:
        """Remove the selected nodes, with everything below them and all they learned."""
        mutate.delete(self, *predicates, include_root=include_root)

    def reset(self, *predicates: NodeSelector, include_root: bool = True, descendants: bool = False) -> None:
        """Learn the selected nodes again from scratch, keeping their settings.

        Their weights are drawn again from the generator that ``rf.seed`` sets, and their statistics are
        measured again when training next starts. ``descendants`` resets everything below them too. A table
        that fields share, of labels or of WordPieces, starts over once every field that reads it does.
        """
        mutate.reset(self, *predicates, include_root=include_root, descendants=descendants)

    @contextmanager
    def override(
        self, *predicates: NodeSelector, strict: bool = True, include_root: bool = True, **values: Any
    ) -> Generator[None, None, None]:
        """Change settings as ``update`` does for the length of a ``with`` block, then change them back::

            with model.override(rf.get("/b"), active=False):
                without_b = model.predict(rows)

        Weights learned inside the block stay.
        """
        with mutate.override(self, *predicates, strict=strict, include_root=include_root, **values):
            yield

    def __reduce__(self) -> tuple[Any, ...]:
        """A model pickles and copies as the file that ``save`` writes, or as its declaration before it has seen data.
        A copy trains and changes by itself."""
        state = {name: value for name, value in vars(self).items() if name not in PASSING}
        return revive, (type(self), self.native.bytes() if self.native.ready else self.native.declaration, state)

    def save(self, path: str | Path) -> Path:
        """Write the model to one safetensors file, making its folder if there is none, and return its path.

        The file holds the declaration, the profile with its labels, the weights and the processors.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.native.save(path, json.dumps(self._extra()))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Read a saved model as one of this class, importing the processors it names. What it reads and predicts is
        what the file says, whatever the class declares."""
        metadata = header(Path(path))["__metadata__"]
        declaration = json.loads(metadata["declaration"])
        model = cls.__new__(cls)
        model.native, text = native.Model.load(Path(path))
        extra = json.loads(text)
        branch = presets.Shape(**extra["branch"]) if "branch" in extra else presets.Shape()
        recipe = presets.Training(**extra["training"])
        model.preset = presets.Preset(width=declaration["width"], branch=branch, training=recipe)
        model.fields, model.predictors, model.history = {}, {}, []
        model.version = metadata.get("version")
        model.preprocess = tuple(process.restore(step, "preprocess") for step in extra["preprocess"])
        model.postprocess = tuple(process.restore(step, "postprocess") for step in extra["postprocess"])
        model._warn_unbounded()
        return model


PASSING = {"native", "predictors", "loops", "_run", "_snapshot"}
"""What a model holds that no copy of it gets as it is: its network, and what is under way."""


def revive(kind: type[Model], saved: bytes | str, state: dict[str, Any]) -> Model:
    """A model of class ``kind`` from what ``Model.__reduce__`` kept of one."""
    model = kind.__new__(kind)
    model.native = native.Model.parse(saved) if isinstance(saved, bytes) else native.Model(saved)
    model.predictors = {}
    vars(model).update(state)
    return model


def header(path: Path) -> dict[str, Any]:
    """The JSON header of a safetensors file, without reading its weights."""
    with path.open("rb") as file:
        size = int.from_bytes(file.read(8), "little")
        # The most that safetensors itself allows.
        text = file.read(size) if 0 < size <= 100_000_000 else b""
    try:
        found = json.loads(text)
    except ValueError:
        found = None
    if not isinstance(found, dict) or "declaration" not in found.get("__metadata__", {}):
        raise ValueError(f"'{path}' is not a relflow model")
    return found


def retaining(who: str, given: Sequence[str] | Mapping[str, str], predictor: native.Predictor) -> dict[str, str]:
    """The columns to carry along, by the name each one gets, none of them a prediction's."""
    if isinstance(given, str) or not all(isinstance(name, str) for name in given):
        raise TypeError(
            f"{who}: retain must be a list of columns, or a mapping from new names to columns, got {given!r}"
        )
    retained = dict(given) if isinstance(given, Mapping) else {name: name for name in given}
    if clash := retained.keys() & set(predictor.columns().names):
        name = min(clash)
        raise ValueError(
            f"{who}: retain names '{name}', which is also predicted. Rename it, as in "
            f"retain={{'true_{name}': '{name}'}}"
        )
    return retained


def load(path: str | Path) -> Model:
    """Read a saved model, importing the processors it names."""
    return Model.load(path)
