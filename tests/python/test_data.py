"""rf.Data and its modules: every place records come from. Each is read afresh on every pass, as training
reads its data once an epoch, and nothing is read until a model's method starts."""

import http.server
import json
import os
import re
import threading

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv
import pyarrow.feather
import pyarrow.parquet as pq
import pytest
import relflow as rf
import shop
from pyarrow import dataset, orc
from relflow.data import opened

duckdb = pytest.importorskip("duckdb")


def read(data, method="predict") -> pa.Table:
    """Every row of one pass, as a method opens the data."""
    return pa.table(opened(data, method))


def records(count: int = 10):
    for at in range(count):
        yield {"id": at, "plan": "pro" if at % 3 else None, "orders": [{"amount": float(at)}] * (at % 2)}


@pytest.fixture
def rows():
    return shop.customers(40).select(["customer_id", "plan", "orders", "churn"])


def model(**fields):
    return rf.Model(**fields, width=16)


def test_data_is_read_by_the_module_that_claims_its_type(rows, tmp_path):
    pq.write_table(rows, tmp_path / "rows.parquet")
    picked = {
        "local": [str(tmp_path / "rows.parquet"), tmp_path / "rows.parquet", [tmp_path / "a.csv", "b.csv"], ("a.csv",)],
        "remote": [f"file://{tmp_path}/rows.parquet", ["s3://shop/a.parquet", "s3://shop/b.parquet"]],
        "polars": [pl.from_arrow(rows), pl.from_arrow(rows).lazy()],
        "arrow": [rows, rows.to_batches()[0], rows.to_reader(), dataset.dataset(rows), rows.to_pylist()],
        "generator": [lambda: rows],
    }
    for name, given in picked.items():
        for data in given:
            assert repr(rf.Data(data)).startswith(f"rf.Data.{name}("), data
    with pytest.raises(TypeError, match="cannot tell how to read int"):
        rf.Data(7)
    for mixed in ([], ["a.parquet", "s3://shop/b.parquet"], ["a.parquet", {"age": 41}]):
        with pytest.raises(TypeError, match="a list holds files, or records"):
            rf.Data(mixed)
    with pytest.raises(ValueError, match="the list of files is empty"):
        rf.Data.local([])
    with pytest.raises(TypeError, match="not another rf.Data"):
        rf.Data(rf.Data(rows))
    with pytest.raises(ValueError, match="is a URL. Read it with rf.Data.remote"):
        rf.Data.local("s3://shop/orders/")
    with pytest.raises(ValueError, match="has no scheme"):
        rf.Data.remote("orders/")
    with pytest.raises(TypeError, match="unexpected keyword argument 'shuffle'"):
        rf.Data.local("orders/", shuffle=10)


def test_a_data_never_changes_and_says_how_much_to_read(rows):
    data = rf.Data(rows, sample=0.5, chunk=7)
    with pytest.raises(AttributeError, match="never changes"):
        data.sample = 1.0
    assert repr(data) == "rf.Data.arrow(..., sample=0.5, chunk=7)"
    # A float is a share of the rows, and an int a number of them.
    assert repr(rf.Data(rows, sample=40)) == "rf.Data.arrow(..., sample=40)"
    for bad in (
        {"sample": 0.0},
        {"sample": 1.5},
        {"sample": 40.0},
        {"sample": 0},
        {"chunk": -1},
    ):
        with pytest.raises(ValueError, match=f"rf.Data: {next(iter(bad))}: "):
            rf.Data(rows, **bad)
    for bad in ({"sample": True}, {"sample": "half"}, {"readers": 1.5}):
        with pytest.raises(TypeError, match=f"rf.Data: {next(iter(bad))}: "):
            rf.Data(rows, **bad)


def test_nothing_is_read_until_a_method_starts_and_each_starts_afresh():
    calls = []

    def customers():
        calls.append(1)
        rng = np.random.default_rng(len(calls))
        for _ in range(64):
            age = float(rng.uniform(18, 80))
            yield {"age": age, "old": age > 50}

    data = rf.Data(customers)
    assert calls == []
    trained = model(age=rf.Number, old=rf.Boolean(predict=True))
    trained.fit(data, epochs=2, batch_size=16)
    # The records are made afresh for every epoch, and again for every method.
    assert len(calls) >= 2
    before = len(calls)
    assert trained.predict(data).height == 64 and len(calls) > before


def test_sampling_is_for_fit_validate_and_profile_alone(rows):
    trained = model(plan=rf.Category, churn=rf.Boolean(predict=True))
    trained.fit(rows, steps=2)
    half = rf.Data(rows, sample=0.5)
    for method in (trained.test, trained.predict, trained.encode):
        with pytest.raises(ValueError, match="only fit, validate and profile take"):
            method(half)

    def read(data, seed: int = 0) -> int:
        """How many rows a profile of `data` read."""
        table = model(plan=rf.Category, churn=rf.Boolean(predict=True)).profile(data, seed=seed).table()
        (plan,) = [row for row in table.to_dicts() if row["field"] == "/plan"]
        return plan["valued"] + plan["null"] + plan["other"]

    # A profile reads its data in order, as much of it as an epoch would.
    assert read(rows) == 40 and read(rf.Data(rows, sample=4)) == 4
    assert 0 < read(half, seed=1) < 40 and read(half, seed=1) == read(half, seed=1)
    tenth = rf.Data(rows, sample=4)
    found = trained.validate(tenth, batch_size=2)
    assert found["loss/validate"] == pytest.approx(trained.validate(rows.slice(0, 4), batch_size=2)["loss/validate"])

    def measured(data):
        found = trained.validate(data, seed=3)
        return {name: value for name, value in found.items() if not name.startswith("throughput")}

    # Losses and metrics count the same rows, drawn from the seed.
    assert measured(rf.Data(rows, sample=0.5)) == measured(rf.Data(rows, sample=0.5)) != measured(rows)


def test_files_of_every_format(rows, tmp_path):
    for at in range(4):
        pq.write_table(rows.slice(at * 10, 10), tmp_path / f"{at}.parquet", row_group_size=5)
    source = opened(tmp_path / "*.parquet", "predict")
    assert source.parts() == 8
    part = pa.RecordBatchReader.from_stream(source.read(3, ["/churn"])).read_all()
    assert part.equals(rows.slice(15, 5).select(["churn"]))
    assert read(str(tmp_path / "*.parquet")).equals(rows)
    pa.feather.write_feather(rows, tmp_path / "rows.arrow", compression="lz4")
    assert read(tmp_path / "rows.arrow").equals(rows)
    flat = rows.drop_columns(["orders"])
    pa.csv.write_csv(flat, tmp_path / "rows.csv")
    # An empty text is a missing one.
    assert read(tmp_path / "rows.csv").to_pylist() == flat.to_pylist() and None in flat["plan"].to_pylist()
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows.to_pylist()))
    assert read(tmp_path / "rows.jsonl").to_pylist() == rows.to_pylist()
    with pytest.raises(Exception, match=r"nothing\.parquet"):
        read(tmp_path / "nothing.parquet")


def test_a_list_of_files_reads_as_one_in_its_order(rows, tmp_path):
    pieces = [rows.slice(at * 10, 10) for at in range(4)]
    for at, piece in enumerate(pieces):
        pq.write_table(piece, tmp_path / f"{at}.parquet", row_group_size=5)
    files = [tmp_path / f"{at}.parquet" for at in (2, 0, 3)]
    want = pa.concat_tables([pieces[2], pieces[0], pieces[3]])
    assert opened(files, "predict").parts() == 6
    assert read(files).equals(want) and read(rf.Data.local(files)).equals(want)
    # Globs among them, and a remote list, whose files are opened at once.
    assert read([tmp_path / "3.parquet", str(tmp_path / "[01].parquet")]).equals(
        pa.concat_tables([pieces[3], *pieces[:2]])
    )
    urls = [f"file://{file}" for file in files]
    assert read(urls).equals(want) and opened(urls, "predict").parts() == 6
    # What goes through pyarrow, too.
    lake = [tmp_path / "x", tmp_path / "y"]
    for folder, piece in zip(lake, pieces):
        folder.mkdir()
        pq.write_table(piece, folder / "part.parquet")
    assert read(lake).equals(pa.concat_tables(pieces[:2]))
    pq.write_table(pieces[0].select(["customer_id"]), tmp_path / "less.parquet")
    (tmp_path / "less").mkdir()
    pq.write_table(pieces[0].select(["customer_id"]), tmp_path / "less" / "part.parquet")
    for odd in ([tmp_path / "0.parquet", tmp_path / "less.parquet"], [tmp_path / "x", tmp_path / "less"]):
        with pytest.raises(ValueError, match="have different columns"):
            read(odd)
    (tmp_path / "rows.csv").write_text("customer_id\n1\n")
    with pytest.raises(ValueError, match="have different columns"):
        read([tmp_path / "0.parquet", tmp_path / "rows.csv"])


def test_parquet_in_an_object_store_is_read_by_row_group_and_column(rows, tmp_path):
    (tmp_path / "orders" / "_temporary").mkdir(parents=True)
    for at in range(2):
        pq.write_table(rows.slice(at * 20, 20), tmp_path / "orders" / f"part-{at}.parquet", row_group_size=5)
    (tmp_path / "orders" / "_SUCCESS").write_text("")
    (tmp_path / "orders" / "_temporary" / "junk.parquet").write_text("not parquet")
    source = opened(f"file://{tmp_path}/orders/", "predict")
    assert source.parts() == 8
    assert pa.table(source).equals(rows)
    part = pa.RecordBatchReader.from_stream(source.read(1, ["/customer_id"])).read_all()
    assert part.column_names == ["customer_id"] and part.num_rows == 5
    assert read(f"file://{tmp_path}/orders/part-*.parquet").equals(rows)
    with pytest.raises(Exception, match="none is in it"):
        read(f"file://{tmp_path}/nothing/")


@pytest.fixture
def store(rows, tmp_path, monkeypatch):
    """An object store with the file ``s3://shop/rows.parquet``, and what signed each request to it."""
    pq.write_table(rows, tmp_path / "rows.parquet")
    file, signed = (tmp_path / "rows.parquet").read_bytes(), []

    class Store(http.server.BaseHTTPRequestHandler):
        """The one file of the bucket `shop`, as S3 gives it."""

        def do_GET(self):
            signed.append(self.headers["authorization"])
            first, last = (self.headers["range"] or "bytes=0-").removeprefix("bytes=").split("-")
            part = file[int(first) : int(last or len(file) - 1) + 1]
            self.send_response(206 if "range" in self.headers else 200)
            self.send_header("content-length", str(len(part)))
            self.send_header("content-range", f"bytes {first}-{int(first) + len(part) - 1}/{len(file)}")
            self.send_header("last-modified", "Sat, 26 Dec 2026 12:00:00 GMT")
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(part)

        do_HEAD = do_GET

        def log_message(self, *_):
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Store) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for name in [name for name in os.environ if name.startswith("AWS_")]:
            monkeypatch.delenv(name)
        monkeypatch.setenv("AWS_ENDPOINT", f"http://127.0.0.1:{server.server_port}")
        monkeypatch.setenv("AWS_ALLOW_HTTP", "true")
        monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
        monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
        yield signed
        server.shutdown()


def test_an_object_store_gets_the_credentials_of_the_environment(rows, store, tmp_path, monkeypatch):
    (tmp_path / "credentials").write_text("[default]\naws_access_key_id = saved\naws_secret_access_key = secret\n")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "somebody")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    assert read("s3://shop/rows.parquet").equals(rows)
    assert store and all("Credential=somebody/" in one for one in store)


def test_an_object_store_gets_what_aws_configure_saved(rows, store, tmp_path, monkeypatch):
    keys = "aws_access_key_id = {0}\naws_secret_access_key = secret\n"
    (tmp_path / "credentials").write_text(f"[default]\n{keys.format('me')}[work]\n{keys.format('us')}")
    (tmp_path / "config").write_text(
        "[default]\nregion = eu-west-1\n[profile work]\nregion = us-west-2\n[profile sso]\nsso_session = x\n"
    )
    for profile, signature in ((None, "Credential=me/{}/eu-west-1/"), ("work", "Credential=us/{}/us-west-2/")):
        if profile:
            monkeypatch.setenv("AWS_PROFILE", profile)
        store.clear()
        assert read("s3://shop/rows.parquet").equals(rows)
        day = re.search(r"/(\d{8})/", store[0])[1]
        assert all(signature.format(day) in one for one in store)
    monkeypatch.setenv("AWS_PROFILE", "sso")
    with pytest.raises(ValueError, match="aws configure export-credentials --profile sso"):
        read("s3://shop/rows.parquet")


def test_everything_that_speaks_arrow(rows):
    want = rows.to_pylist()
    for data in (
        rows,
        pl.from_arrow(rows),
        duckdb.sql("select * from rows"),
        want,
        rows.to_reader(),
        lambda: rows.to_reader(),
        lambda: iter(rows.to_batches(max_chunksize=7)),
    ):
        assert read(data).to_pylist() == want
    reader = rf.Data(rows.to_reader())
    # A reader is read once, when a method first opens it, and kept for every later method.
    assert read(reader).to_pylist() == read(reader).to_pylist() == want


def test_datasets_read_only_what_is_needed(rows, tmp_path):
    pq.write_to_dataset(rows, tmp_path / "lake", partition_cols=["plan"])
    lake = dataset.dataset(tmp_path / "lake", partitioning="hive")
    assert sorted(read(lake)["customer_id"].to_pylist()) == list(range(40))
    source = opened(lake, "predict")
    part = pa.RecordBatchReader.from_stream(source.read(0, ["/churn"])).read_all()
    assert part.column_names == ["churn"]
    model(plan=rf.Category, churn=rf.Boolean(predict=True)).fit(lake, steps=2)


def test_a_function_that_yields_records_makes_them_afresh_every_pass():
    data = rf.Data(lambda: records())
    for _ in range(2):
        table = read(data)
        assert table["id"].to_pylist() == list(range(10))
    assert table.schema.field("orders").type == pa.list_(pa.struct([("amount", pa.float64())]))


def test_records_are_read_thousands_at_a_time_with_the_first_ones_columns():
    table = read(lambda: records(10_000))
    assert table.num_rows == 10_000 and table["plan"].null_count == 3334


def test_a_declared_schema_reads_columns_the_first_records_leave_empty():
    schema = pa.schema([("id", pa.int32()), ("plan", pa.string())])
    with pytest.raises(TypeError, match="leave plan empty"):
        read(lambda: ({"id": at, "plan": None} for at in range(3)))
    table = read(rf.Data.generator(lambda: ({"id": at, "plan": None} for at in range(3)), schema=schema))
    assert table.schema == schema
    assert read(rf.Data.generator(lambda: iter([]), schema=schema)).num_rows == 0
    with pytest.raises(ValueError, match="made no records"):
        read(lambda: iter([]))
    with pytest.raises(TypeError, match="must be an Arrow schema"):
        rf.Data.generator(lambda: records(), schema={"id": "int"})


def test_records_that_stray_from_the_first_ones_are_refused():
    def strays():
        yield from ({"id": at, "up": at % 2 == 0} for at in range(5000))
        yield {"id": "five", "up": True}

    with pytest.raises((TypeError, ValueError), match="do not match the first records"):
        read(strays)
    # The model's method raises what the function raised.
    trained = model(id=rf.Number, up=rf.Boolean(predict=True))
    with pytest.raises(TypeError, match="do not match the first records"):
        trained.fit(strays, epochs=1)


def test_an_iterator_used_up_is_refused_not_read_as_nothing():
    made = records()
    with pytest.raises(TypeError, match="only once"):
        rf.Data(made)
    data = rf.Data(lambda: made)
    read(data)
    # Raised while Arrow streams the records, so it arrives as Arrow's error, saying why.
    with pytest.raises((TypeError, pa.ArrowInvalid), match="used up"):
        read(data)


def test_a_function_may_still_yield_batches_or_return_a_table():
    table = pa.table({"id": list(range(10))})
    assert read(lambda: iter(table.to_batches(max_chunksize=4))) == table
    assert read(lambda: table) == table
    assert read(lambda: [{"id": at} for at in range(10)])["id"].to_pylist() == list(range(10))


def test_polars_frames_and_queries():
    frame = pl.DataFrame({"id": list(range(10)), "plan": ["pro", "free"] * 5})
    assert read(frame)["id"].to_pylist() == list(range(10))
    query = frame.lazy().filter(pl.col("id") % 2 == 0).with_columns(twice=pl.col("id") * 2)
    source = opened(query, "predict")
    assert source.schema().names == ["id", "plan", "twice"]
    assert pa.table(source)["twice"].to_pylist() == [0, 4, 8, 12, 16]
    assert pa.RecordBatchReader.from_stream(source.read(0, ["/twice"], 2)).read_all().column_names == ["twice"]


def test_duckdb_runs_its_query_afresh_on_every_pass(tmp_path):
    path = tmp_path / "shop.duckdb"
    with duckdb.connect(str(path)) as connection:
        connection.sql("CREATE TABLE orders AS SELECT range AS id, range * 1.5 AS amount FROM range(10)")
    query = rf.Data.duckdb(
        "SELECT * FROM orders WHERE id >= $least ORDER BY id", database=path, parameters={"least": 4}
    )
    for _ in range(2):
        assert read(query)["id"].to_pylist() == [4, 5, 6, 7, 8, 9]
    assert opened(query, "fit").schema().names == ["id", "amount"]
    with pytest.raises(ValueError, match="exactly one SELECT"):
        read(rf.Data.duckdb("DROP TABLE orders", database=path))


def test_duckdb_reads_files_for_you(tmp_path):
    pq.write_table(pa.table({"id": [3, 1, 2]}), tmp_path / "ids.parquet")
    query = rf.Data.duckdb(f"SELECT * FROM read_parquet('{tmp_path}/*.parquet') ORDER BY id")
    assert read(query)["id"].to_pylist() == [1, 2, 3]


def test_files_relflow_cannot_read_itself_go_through_arrow(tmp_path):
    table = pa.table({"id": list(range(12)), "amount": [float(at) for at in range(12)]})
    writers = {
        "parquet": pq.write_table,
        "orc": orc.write_table,
        "csv": pyarrow.csv.write_csv,
        "arrow": pyarrow.feather.write_feather,
    }
    for suffix, write in writers.items():
        for part in range(2):
            write(table.slice(6 * part, 6), tmp_path / f"{part}.{suffix}")
        assert read(tmp_path / f"0.{suffix}").num_rows == 6
        assert read(str(tmp_path / f"*.{suffix}"))["id"].to_pylist() == list(range(12))
    (tmp_path / "folder").mkdir()
    pq.write_table(table, tmp_path / "folder/orders.parquet")
    assert read(tmp_path / "folder").num_rows == 12
    # Files that need settings are a scan or a dataset.
    pyarrow.csv.write_csv(table, tmp_path / "semi.csv", pyarrow.csv.WriteOptions(delimiter=";"))
    assert read(pl.scan_csv(tmp_path / "semi.csv", separator=";"))["id"].to_pylist() == list(range(12))


def test_one_data_goes_to_several_methods_and_sets_its_own_readers(rows, tmp_path):
    for at in range(4):
        pq.write_table(rows.slice(at * 10, 10), tmp_path / f"{at}.parquet", row_group_size=5)
    data = rf.Data(tmp_path / "*.parquet", readers=1, chunk=3)
    trained = model(plan=rf.Category, churn=rf.Boolean(predict=True))
    trained.fit(data, data, epochs=2, batch_size=8)
    assert trained.profile(data).table().height == 2
    assert trained.predict(data).height == 40
    assert "loss/test" in trained.test(data)


def test_training_reads_records_from_a_function():
    def customers():
        rng = np.random.default_rng(0)
        for _ in range(512):
            age = float(rng.uniform(18, 80))
            yield {"age": age, "old": age > 50}

    trained = model(age=rf.Number, old=rf.Boolean(predict=True))
    trained.fit(customers, customers, epochs=3, learning_rate=1e-2)
    reports = trained.history
    assert len(reports) == 3 and reports[-1]["validation"] < reports[0]["validation"]


SUFFIXES = (".parquet", ".arrow", ".jsonl", ".csv")


@pytest.fixture(scope="module")
def churner():
    trained = model(plan=rf.Category, churn=rf.Boolean(predict=True))
    trained.fit(shop.customers(40), steps=2)
    return trained


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_predictions_go_to_a_file_after_those_it_holds(churner, rows, suffix, tmp_path):
    # The folder is made.
    path, want = tmp_path / "out" / f"rows{suffix}", churner.predict(rows, retain=["customer_id"])
    for times in (1, 2, 3):
        assert churner.predict(rows, into=path, retain=["customer_id"], batch_size=16) is None
        found = pl.from_arrow(read(path))
        assert found["customer_id"].to_list() == want["customer_id"].to_list() * times
        chances = found["churn.probability"] if suffix == ".csv" else found["churn"].struct["probability"]
        assert chances.to_list() == pytest.approx(want["churn"].struct["probability"].to_list() * times)
    if suffix == ".parquet":
        # One row group for the batches of every call.
        assert pq.ParquetFile(path).num_row_groups == 1
    if suffix == ".csv":
        assert found.columns == ["customer_id", "churn.value", "churn.probability", "churn.present"]
    assert [file.name for file in path.parent.iterdir()] == [path.name]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_file_of_other_columns_or_another_format_is_refused_and_kept(churner, rows, suffix, tmp_path):
    path = tmp_path / f"rows{suffix}"
    churner.predict(rows, into=path, retain=["customer_id"])
    held = path.read_bytes()
    for retain, why in (
        (["plan"], "it has 'customer_id'.* where they have 'plan'"),
        (["customer_id", "plan"], "'plan'"),
    ):
        with pytest.raises(ValueError, match=f"rows{suffix}' cannot take these predictions: .*{why}"):
            churner.predict(rows, into=path, retain=retain)
        assert path.read_bytes() == held
    path.write_text("no such file\n")
    with pytest.raises(ValueError, match="cannot take these predictions"):
        churner.predict(rows, into=path, retain=["customer_id"])
    assert path.read_text() == "no such file\n" and list(tmp_path.iterdir()) == [path]


def test_a_target_of_another_type_does_not_fit(churner, rows, tmp_path):
    number = model(plan=rf.Category, churn=rf.Enum(values=["no", "yes"], predict=True))
    number.fit(pl.from_arrow(rows).with_columns(churn=pl.lit("no")), steps=1)
    for suffix, why in (
        (".parquet", "(Boolean).* where they have"),
        (".jsonl", "true or false where they have a text"),
    ):
        path = tmp_path / f"rows{suffix}"
        churner.predict(rows, into=path)
        with pytest.raises(ValueError, match=re.escape(why) if suffix == ".jsonl" else why):
            number.predict(rows, into=path)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("there", [True, False])
def test_a_job_that_fails_leaves_the_file_as_it_was(churner, rows, suffix, there, tmp_path):
    path = tmp_path / f"rows{suffix}"
    if there:
        churner.predict(rows, into=path, retain=["customer_id"])
    held = path.read_bytes() if there else None

    def broken():
        yield rows
        raise LookupError("the rest is gone")

    with pytest.raises(LookupError, match="the rest is gone"):
        churner.predict(broken, into=path, retain=["customer_id"], batch_size=16)
    assert [file.read_bytes() for file in tmp_path.iterdir()] == ([held] if there else [])


def test_a_file_that_changes_meanwhile_is_not_overwritten(rows, tmp_path):
    path = tmp_path / "rows.jsonl"

    @rf.postprocess
    def meddle(table):
        if table["customer_id"][0] > 0:
            path.write_text("somebody else's\n")
        return table

    trained = model(plan=rf.Category, churn=rf.Boolean(predict=True), postprocess=meddle)
    trained.fit(rows, steps=1)
    with pytest.raises(RuntimeError, match="changed while these predictions were made, so they are in"):
        trained.predict(rows, into=path, retain=["customer_id"], batch_size=16)
    [aside] = [file for file in tmp_path.iterdir() if file != path]
    assert path.read_text() == "somebody else's\n" and len(aside.read_text().splitlines()) == 40


def test_files_of_other_writers_are_added_to(churner, rows, tmp_path):
    want = churner.predict(rows, retain=["customer_id"])
    want.write_parquet(tmp_path / "polars.parquet")
    pq.write_table(want.to_arrow(), tmp_path / "pyarrow.parquet", row_group_size=7)
    want.write_ipc(tmp_path / "polars.arrow")
    # Without a line break at its end.
    (tmp_path / "rows.jsonl").write_text(want.write_ndjson().rstrip())
    for path in list(tmp_path.iterdir()):
        churner.predict(rows, into=path, retain=["customer_id"])
        assert read(path)["customer_id"].to_pylist() == want["customer_id"].to_list() * 2


def test_every_reader_opens_lists_that_a_branch_cut_or_read_no_record_of(tmp_path):
    class Order(rf.Branch):
        amount = rf.Number(predict=True)
        heading = rf.Vector(size=2, predict=True)

    trained = model(plan=rf.Category, orders=Order(length=2), going=rf.Vector(size=2, predict=True))
    trained.fit(shop.customers(40), steps=2)
    order = {"channel": "web"}
    held = [[order] * 4, [None, order], [], None]
    path = tmp_path / "rows.parquet"
    trained.predict(pa.table({"plan": ["free"] * 4, "orders": held}), into=path)
    for found in (pq.read_table(path).to_pylist(), pl.read_parquet(path).to_dicts(), duckdb_rows(path)):
        first, second, empty, none = (row["orders"] for row in found)
        # Of four records, the model read the last two.
        assert [record["amount"] is None for record in first] == [True, True, False, False]
        assert second[0] is None and len(second[1]["heading"]["value"]) == 2
        assert (empty, none) == ([], None)
    # Vectors keep their size outside of lists.
    assert pl.read_parquet(path)["going"].struct["value"].dtype == pl.Array(pl.Float32, 2)


def duckdb_rows(path):
    return pl.from_arrow(duckdb.sql(f"select * from '{path}'").to_arrow_table()).to_dicts()


def test_predictions_need_a_file_that_can_hold_them(churner, rows, tmp_path):
    with pytest.raises(ValueError, match="Name a file that ends with"):
        churner.predict(rows, into=tmp_path / "out.txt")
    with pytest.raises(ValueError, match="files on this machine"):
        churner.predict(rows, into="s3://shop/out.parquet")

    @rf.postprocess
    def listed(table):
        return table.with_columns(ids=pl.concat_list("customer_id"))

    lists = model(plan=rf.Category, churn=rf.Boolean(predict=True), postprocess=listed)
    lists.fit(rows, steps=1)
    with pytest.raises(ValueError, match="CSV holds no lists, and 'ids' is one"):
        lists.predict(rows, into=tmp_path / "out.csv", retain=["customer_id"])
    assert not list(tmp_path.iterdir())
