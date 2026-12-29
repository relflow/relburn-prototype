"""The examples for someone new run as they are written: the scripts the docs offer, the README's schema, and the
example on the package's page."""

import re
import runpy
from pathlib import Path

import polars as pl
import pytest
import relflow as rf

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "docs" / "starlight" / "public" / "examples"
README = (ROOT / "README.md").read_text(encoding="utf-8")
PAGE = (ROOT / "python" / "README.md").read_text(encoding="utf-8")


def blocks(text):
    return re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)


def test_the_churn_script_scores_its_requests(capsys):
    runpy.run_path(str(EXAMPLES / "churn" / "churn.py"), run_name="__main__")
    said = [line.split(": ") for line in capsys.readouterr().out.splitlines() if line.startswith("customer-")]
    assert [name for name, _ in said] == ["customer-01", "customer-02"]
    assert all(0 < float(chance) < 1 for _, chance in said)


def test_the_repeat_purchase_script_trains_saves_and_scores(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["repeat_purchase.py", "--output", str(tmp_path / "run")])
    runpy.run_path(str(EXAMPLES / "repeat-purchase" / "repeat_purchase.py"), run_name="__main__")
    said = dict(line.split(": ") for line in capsys.readouterr().out.splitlines() if ": 0." in line)
    assert float(said["recent"]) > float(said["less-recent"])
    assert (tmp_path / "run" / "customer.rf").stat().st_size > 0


def test_the_readme_trains_and_predicts_as_written(tmp_path, monkeypatch, capsys):
    train, predict = blocks(README)
    usage = [
        {"month": f"2026-0{month}-01", "minutes": 60.0 * month, "data_gb": 1.0, "overage_fee": 0.0} for month in (1, 2)
    ]
    tickets = [{"channel": "chat", "resolved": True, "days_open": 2.0}]
    rows = [
        {
            "customer_id": f"c-{at}",
            "plan": ["basic", "plus"][at % 2],
            "tenure_months": float(at),
            "monthly_usage": usage,
            "support_tickets": tickets,
            "churn_90d": at % 3 == 0,
        }
        for at in range(48)
    ]
    monkeypatch.chdir(tmp_path)
    for split in ("train", "validation", "test"):
        (tmp_path / "customers" / split).mkdir(parents=True)
        pl.DataFrame(rows).write_parquet(tmp_path / "customers" / split / "part-0.parquet")
    pl.DataFrame(rows[:3]).drop("churn_90d").write_parquet(tmp_path / "customers" / "requests.parquet")
    exec(compile(train, "README.md", "exec"), names := {"__name__": "readme"})  # noqa: S102 - an example of our own
    assert ".churn_90d/test.auc.content" in names["test_metrics"]
    exec(compile(predict, "README.md", "exec"), names)  # noqa: S102 - an example of our own
    assert names["result"].columns == ["customer_id", "churn_90d"]
    assert "c-2" in capsys.readouterr().out


def test_the_example_on_the_package_page_runs_as_written(tmp_path, monkeypatch, capsys):
    (example,) = blocks(PAGE)
    monkeypatch.chdir(tmp_path)  # it saves its model where it runs
    exec(compile(example, "README.md", "exec"), {"__name__": "readme"})  # noqa: S102 - an example of our own
    said = capsys.readouterr().out
    assert (tmp_path / "churn.rf").stat().st_size > 0
    # The test's metrics, the predictions and the loaded model, in that order.
    marks = ["'.churn/test.auc.content'", "┆ churn", "Customer(width=128)"]
    assert [said.find(mark) >= 0 for mark in marks] == [True] * len(marks), said[:400]
    assert sorted(marks, key=said.find) == marks


@pytest.mark.parametrize(
    "path",
    sorted((ROOT / "docs" / "starlight" / "src" / "content" / "docs").rglob("*.mdx")),
    ids=lambda path: path.stem,
)
def test_the_pages_name_only_what_the_package_has(path):
    """Every ``rf.<name>`` that a page's Python uses is there."""
    for code in blocks(path.read_text(encoding="utf-8")):
        for name in set(re.findall(r"\brf\.([A-Za-z]\w*)", code)):
            assert hasattr(rf, name), f"{path.name} uses rf.{name}"
