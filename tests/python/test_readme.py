"""The examples for someone new run as they are written: the README's, and the one on the package's page."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text(encoding="utf-8").split("\n### Try it\n", 1)[1].split("\n### ", 1)[0]
PAGE = (ROOT / "python" / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("text", "saved", "told"),
    [(README, "models/churn.rf", ["'validation'", "┆ orders"]), (PAGE, "churn.rf", ["┆ churn"])],
    ids=["readme", "page"],
)
def test_the_example_for_someone_new_runs_as_written(text, saved, told, tmp_path, monkeypatch, capsys):
    (example,) = re.findall(r"```python\n(.*?)```", text, flags=re.DOTALL)
    monkeypatch.chdir(tmp_path)  # it saves its model where it runs
    exec(compile(example, "README.md", "exec"), {"__name__": "readme"})  # noqa: S102 - an example of our own
    said = capsys.readouterr().out
    assert (tmp_path / saved).stat().st_size > 0
    # The last epoch where it is shown, the test's metrics, the predictions and the loaded model, in that order.
    marks = [*told[:-1], "'.churn/test.auc.content'", told[-1], "Customer(width=128)"]
    assert [said.find(mark) >= 0 for mark in marks] == [True] * len(marks), said[:400]
    assert sorted(marks, key=said.find) == marks
