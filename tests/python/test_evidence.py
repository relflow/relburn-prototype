"""Every file of evidence keeps its contract (evidence/README.md): it stands alone, it runs, and the docs can read it.

What the docs demand of a file is in relflow's docs/starlight/src/evidence: `data.ts` reads the header and the prose,
`metadata.ts` the review, `catalog.ts` the tags and their vocabulary, and `metrics.ts` follows the paths into a run."""

import ast
import re
import sys
import tomllib
from pathlib import Path

import pytest

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence"
sys.path.insert(0, str(EVIDENCE))
import run

FILES = sorted((EVIDENCE / "experiments").glob("*.py"))
KINDS = {
    *("Controlled comparison", "Baseline reference", "Before and after", "Recorded conditions"),
    "Recorded measurement",
}
FORMATS = {"number", "percent", "error", "auc"}
CAPABILITIES = {"computation", "structure", "representation", "training", "reliability"}
# The docs' vocabulary, without the types relflow does not have.
TYPES = {
    *("Number", "Vector", "Coordinates", "Ordinal", "Category", "Boolean", "Enum"),
    *("Hash", "Set", "Group", "Period", "Duration", "Text", "Index"),
}
CONDITIONS = {
    *("unseen-identities", "longer-collections", "new-combinations", "unseen-values", "unseen-inputs"),
    *("extrapolation", "missing-inputs", "value-states", "changed-associations", "transformations"),
    *("varying-collections", "hidden-values", "noise", "limited-information", "training-updates"),
    *("transfer", "objectives", "representations", "numeric-extremes", "fresh-records"),
}
# What a header holds, and nothing else: a key that no reader knows is a mistake, or no longer needed.
HEADER = {"evidence-id", "title", "description", "evidence-group", "evidence-readout", "evidence-review"}
REVIEW = {"question", "modeling", "note", "comparison"}
COMPARISON = {"kind", "metric", "definition", "direction", "conditions"}


def filled(*values):
    return all(isinstance(value, str) and value.strip() for value in values)


def paths(header):
    """Every path into a run that a header names."""
    shown = [readout["metric"] for readout in header["evidence-readout"]]
    return shown + [condition["path"] for condition in header["evidence-review"]["comparison"]["conditions"]]


@pytest.fixture(params=FILES, ids=lambda path: path.stem)
def path(request):
    return request.param


def test_the_docs_can_read_its_header(path):
    source = path.read_text(encoding="utf-8")
    assert source.startswith("# %% [markdown]\n# ---\n")
    header = run.header(path)
    assert set(header) == HEADER
    assert header["evidence-id"] == path.stem and re.fullmatch(r"P\d+", path.stem)
    assert filled(header["title"], header["description"], header["evidence-group"])
    assert header["title"].endswith("?")
    assert 1 <= len(header["evidence-readout"]) <= 3
    for readout in header["evidence-readout"]:
        assert set(readout) == {"label", "metric", "format"}
        assert filled(readout["label"]) and readout["format"] in FORMATS

    review = header["evidence-review"]
    assert set(review) == REVIEW and review["question"] == header["title"]
    assert filled(review["modeling"]) and isinstance(review["note"], str)
    comparison = review["comparison"]
    assert COMPARISON <= set(comparison) <= COMPARISON | {"domain"}
    assert comparison["kind"] in KINDS
    assert filled(comparison["metric"], comparison["definition"], comparison["direction"])
    least, most = comparison.get("domain", (0, 1))
    assert least < most
    assert len(comparison["conditions"]) > 1, "a comparison has two sides"
    for condition in comparison["conditions"]:
        assert set(condition) == {"label", "path", "format"}
        assert filled(condition["label"]) and condition["format"] in FORMATS

    # A page shows an example record and how the comparison is framed, each from its own section.
    cell = source[: source.index("\n# %%\n")]
    assert re.findall(r"^# ## (.*)$", cell, re.MULTILINE) == ["Example", "Comparison"]
    assert "# ```yaml\n" in cell


def test_the_docs_can_read_its_tags(path):
    source = path.read_text(encoding="utf-8")
    assert source.count("\n# /// script\n") == 1
    (block,) = re.findall(r"^# %%\n# /// script\n((?:#(?: .*)?\n)*)# ///$", source, re.MULTILINE)
    tags = tomllib.loads("\n".join(line[2:] for line in block.splitlines()))["tool"]["relflow"]["evidence"]
    assert set(tags) == {"capability", "types", "conditions"} and tags["capability"] in CAPABILITIES
    assert set(tags["types"]) <= TYPES and len(set(tags["types"])) == len(tags["types"])
    assert tags["conditions"] and set(tags["conditions"]) <= CONDITIONS
    assert len(set(tags["conditions"])) == len(tags["conditions"])


def test_it_stands_alone(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names]
    imports += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    allowed = {"numpy", "polars", "relflow"} | sys.stdlib_module_names
    assert {name.split(".")[0] for name in imports} <= allowed
    assert not any(isinstance(node, ast.Attribute) and node.attr.startswith("_") for node in ast.walk(tree))


def test_its_seed_decides_everything(path):
    source = path.read_text(encoding="utf-8")
    assert set(re.findall(r"np\.random\.(\w+)", source)) <= {"default_rng"}
    draws = re.search(r"\bmodel\.(extend|reset)\(", source)
    assert not draws or "rf.seed(" in source, "extend and reset draw new weights from the generator that rf.seed sets"


def test_it_repeats_and_measures_what_its_header_names(path):
    result, again = run.measure(path, seeds=1, steps=2), run.measure(path, seeds=1, steps=2)
    assert result["outcome"] in ("met", "not_met"), result.get("error")
    first, second = (
        {name: claim["value"] for name, claim in each["metrics"]["checks"].items()} for each in (result, again)
    )
    # Threads add up in any order, which moves the last digits. Data in another order moves the first ones.
    assert first == pytest.approx(second, rel=1e-4, abs=1e-6)
    for steps in paths(run.header(path)):
        value = result["metrics"]
        for step in steps:
            value = value[step]
        assert isinstance(value, float), steps
