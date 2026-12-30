import json
import logging
import signal
import subprocess
import sys
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pytest
import shop

ARROW = "application/vnd.apache.arrow.stream"


def post(url, body, kind="application/json"):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(f"{url}/predict", data, {"content-type": kind})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def ask(url, body):
    status, text = post(url, body)
    return status, json.loads(text)


def test_requests_get_what_predict_gives(model):
    rows = shop.customers(40, 11).drop_columns(["churn", "spend", "going"])
    want = model.predict(rows, retain=["customer_id"]).to_dicts()
    with model.serve(port=0, threads=3, retain=["customer_id"]) as server:
        assert server.url in repr(server)

        def check(answer, want):
            assert answer["error"] is None
            told = answer["predictions"]
            assert told["customer_id"] == want["customer_id"] and told["leaves"] == want["leaves"]
            assert told["churn"]["probability"] == pytest.approx(want["churn"]["probability"], abs=1e-5)
            assert told["going"]["value"] == pytest.approx(want["going"]["value"], abs=1e-5)
            assert len(told["orders"]) == len(want["orders"])

        with ThreadPoolExecutor(8) as pool:
            for (status, answer), expected in zip(
                pool.map(lambda row: ask(server.url, row), rows.to_pylist()), want, strict=True
            ):
                assert status == 200
                check(answer, expected)
        status, answers = ask(server.url, rows.to_pylist())
        assert status == 200 and len(answers) == 40
        for answer, expected in zip(answers, want, strict=True):
            check(answer, expected)

        out = pa.BufferOutputStream()
        with pa.ipc.new_stream(out, rows.schema) as writer:
            writer.write_table(rows)
        status, body = post(server.url, out.getvalue().to_pybytes(), ARROW)
        assert status == 200
        table = pa.ipc.open_stream(body).read_all()
        assert table["leaves"].to_pylist() == [row["leaves"] for row in want]
        assert table["error"].null_count == 40

        schema = json.loads(urllib.request.urlopen(f"{server.url}/schema").read())
        assert [column["name"] for column in schema["inputs"]][:3] == ["customer_id", "born", "plan"]
        assert server.native.running
    assert not server.native.running
    with pytest.raises(OSError):
        ask(server.url, {})


def test_bad_requests_are_told_why(model):
    good = shop.customers(1, 12).to_pylist()[0]
    with model.serve(port=0, threads=2, strict=True) as server:
        status, answer = ask(server.url, {**good, "latitude": 95.0})
        assert status == 422 and "beyond ±90 degrees" in answer["error"]["message"]
        status, answer = ask(server.url, [good, {**good, "latitude": 95.0}, {**good, "plans": 3}])
        assert status == 200
        assert [row["error"] is None for row in answer] == [True, False, False]
        assert "plans" in answer[2]["error"]["message"]
        assert ask(server.url, {**good, "born": "long ago"})[0] == 422
        assert post(server.url, b"{")[0] == 400


def test_a_processor_that_fails_says_so():
    import relflow as rf

    @rf.preprocess
    def picky(table):
        if table["x"].to_list() == [13.0]:
            raise LookupError("no thirteen")
        return table

    model = rf.Model(x=rf.Number, y=rf.Boolean(predict=True), width=16, preprocess=picky)
    model.fit(pa.table({"x": [1.0, 2.0], "y": [True, False]}), steps=1)
    with model.serve(port=0, threads=1) as server:
        status, answer = ask(server.url, {"x": 13})
        assert status == 422 and "no thirteen" in answer["error"]["message"]
        assert ask(server.url, {"x": 12})[0] == 200


def test_what_fails_in_the_server_is_logged_and_not_told(caplog):
    import relflow as rf

    @rf.postprocess
    def joined(table):
        raise LookupError("no table 'accounts'")

    model = rf.Model(x=rf.Number, y=rf.Boolean(predict=True), width=16, postprocess=joined)
    model.fit(pa.table({"x": [1.0, 2.0], "y": [True, False]}), steps=1)
    with model.serve(port=0, threads=1) as server, caplog.at_level(logging.ERROR, logger="relflow"):
        assert not caplog.records
        status, answer = ask(server.url, {"x": 12})
    assert status == 500 and "accounts" not in answer["error"]["message"]
    [record] = caplog.records
    assert record.component == "serve"
    said = "".join(traceback.format_exception(record.exc_info[1]))
    assert "no table 'accounts'" in said and "in joined" in said


def test_a_saved_model_is_served_from_the_shell(model, tmp_path):
    path = tmp_path / "shop.rf"
    model.save(path)
    command = [
        sys.executable,
        "-m",
        "relflow",
        "serve",
        str(path),
        "--port",
        "0",
        "--threads",
        "2",
        "--retain",
        "customer_id",
    ]
    process = subprocess.Popen(command, cwd=Path(__file__).parent, stderr=subprocess.PIPE, text=True)
    try:
        url = process.stderr.readline().split()[-1]
        row = shop.customers(1, 13).to_pylist()[0]
        status, answer = ask(url, row)
        assert status == 200
        want = model.predict([row])["churn"].to_list()[0]["probability"]
        assert answer["predictions"]["churn"]["probability"] == pytest.approx(want, abs=1e-5)
    finally:
        process.send_signal(signal.SIGTERM)
        assert process.wait(20) == (1 if sys.platform == "win32" else 0)  # Windows ends a program at once
