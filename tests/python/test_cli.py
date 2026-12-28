"""The command line, run as a user runs it: the installed program in a fresh process."""

import json
import shutil
import signal
import subprocess
import sys
import sysconfig
import urllib.request
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import relflow as rf
import shop

HERE = Path(__file__).parent
PROGRAM = shutil.which("relflow", path=sysconfig.get_path("scripts"))


def run(*arguments):
    """Run the installed program and return its status, stdout and stderr."""
    assert PROGRAM, "the package must install its relflow program"
    done = subprocess.run(
        [PROGRAM, *map(str, arguments)], cwd=HERE, capture_output=True, encoding="utf-8", timeout=120, check=False
    )
    return done.returncode, done.stdout, done.stderr


@pytest.fixture(scope="module")
def saved(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("cli") / "shop.rf"
    model.save(path)
    return path


@pytest.fixture(scope="module")
def customers(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "customers.parquet"
    pq.write_table(shop.customers(30, 21), path)
    return path


def test_help_version_and_usage_errors():
    code, out, _ = run("--help")
    assert code == 0 and all(name in out for name in ("inspect", "predict", "serve"))
    assert run("predict", "--help")[0] == 0
    assert run("--version")[:2] == (0, f"relflow {rf.__version__}\n")
    for wrong in (
        [],
        ["predcit"],
        ["predict", "m.rf"],
        ["predict", "m.rf", "new.csv"],
        ["serve", "m.rf", "--port", "x"],
    ):
        code, out, err = run(*wrong)
        assert (code, out) == (2, "") and "error:" in err, wrong


def test_inspect_shows_a_saved_model(saved, model):
    code, out, err = run("inspect", saved)
    assert (code, err) == (0, "")
    assert out.startswith(repr(model))
    assert str(model.profiled.table()) in out
    done = subprocess.run(
        [sys.executable, "-m", "relflow", "inspect", str(saved)],
        cwd=HERE,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert done.stdout == out, "the module is the same program"


def test_predict_writes_what_predict_returns(saved, model, customers, tmp_path):
    want = model.predict(str(customers), retain=["customer_id"], batch_size=7)
    settings = ["--retain", "customer_id", "--batch-size", "7", "--device", "cpu"]
    code, out, err = run("predict", saved, customers, "--into", tmp_path / "said.parquet", *settings)
    assert (code, out, err) == (0, "", "")
    assert pl.read_parquet(tmp_path / "said.parquet").equals(want)
    # Several files are read in their order as one.
    assert run("predict", saved, customers, customers, "--into", tmp_path / "twice.parquet")[0] == 0
    assert pl.read_parquet(tmp_path / "twice.parquet").height == 60


def test_what_goes_wrong_is_said_in_a_line(saved, tmp_path):
    rows = shop.customers(5, 22).to_pylist()
    rows[3]["latitude"] = 95.0
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "bad.parquet")
    code, _, err = run("predict", saved, tmp_path / "bad.parquet", "--into", tmp_path / "said.parquet")
    assert code == 1 and "beyond ±90 degrees" in err and "Traceback" not in err
    # Or say what was wrong with each row in a column, and predict the rest.
    column = ["--errors", "column"]
    assert run("predict", saved, tmp_path / "bad.parquet", "--into", tmp_path / "said.parquet", *column)[0] == 0
    errors = pl.read_parquet(tmp_path / "said.parquet")["error"].to_list()
    assert [why is None for why in errors] == [True, True, True, False, True]
    code, _, err = run("inspect", tmp_path / "missing.rf")
    assert code == 1 and "missing.rf" in err


def test_serve_answers_until_terminated(saved, model):
    command = [PROGRAM, "serve", str(saved), "--port", "0", "--threads", "2", "--retain", "customer_id"]
    server = subprocess.Popen(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = server.stderr.readline()
        assert line.startswith(f"serving {saved} on "), line
        url = line.split()[-1]
        with urllib.request.urlopen(f"{url}/health", timeout=10) as response:
            assert json.loads(response.read())["status"] == "ok"
        row = shop.customers(1, 23).to_pylist()[0]
        request = urllib.request.Request(
            f"{url}/predict", json.dumps(row).encode(), {"content-type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.headers["X-RelFlow-Model-Version"] == rf.__version__
            answer = json.loads(response.read())["predictions"]
        want = model.predict([row], retain=["customer_id"]).to_dicts()[0]
        assert answer["customer_id"] == row["customer_id"]
        assert answer["churn"]["probability"] == pytest.approx(want["churn"]["probability"], abs=1e-5)
    finally:
        server.send_signal(signal.SIGTERM)
        server.communicate(timeout=20)
    assert server.returncode == (1 if sys.platform == "win32" else 0)  # Windows ends a program at once
