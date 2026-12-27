# /// script
# requires-python = ">=3.12"
# dependencies = ["relflow"]
#
# [tool.uv.sources]
# relflow = { path = ".." }
# ///
"""Run the evidence, and say which of it holds.

python evidence/run.py                     all of it
python evidence/run.py P001 P022           some
python evidence/run.py P001 --seeds 10     each at its own seed and nine more, with the range of every number
python evidence/run.py --jobs 8            seeds and files side by side, a core each
python evidence/run.py --steps 20          a smoke run: training stops early, so it proves nothing
python evidence/run.py --json run.json     also write the record that the docs read
python evidence/run.py --readme            also write the tables of results in evidence/README.md

evidence/README.md says what a file of evidence has to be.
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import importlib.util
import inspect
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

FOLDER = Path(__file__).resolve().parent


def header(path):
    """The front matter of a file: the YAML between its first two `# ---` lines."""
    return yaml.safe_load(
        "\n".join(line[2:] for line in path.read_text(encoding="utf-8").split("# ---\n")[1].splitlines())
    )


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def claims(path, seed=None, steps=None):
    """What a file claims at a seed, its own if none is given, with every `fit` cut to `steps` if there are any: the
    seed, its claims, the seconds they took, and what stopped it if something did."""
    import relflow as rf

    fit, found, began, stopped = rf.Model.fit, [], time.perf_counter(), None
    if steps is not None:

        def cut(*given, **settings):
            asked = settings.get("steps")
            return fit(*given, **settings | {"steps": steps if asked is None else min(steps, asked)})

        rf.Model.fit = cut
    try:
        module = load(path)
        seed = inspect.signature(module.evidence).parameters["seed"].default if seed is None else seed
        for claim, measured, sign, limit in module.evidence(seed):
            found.append((claim, float(measured), sign, limit))
    except Exception as error:  # noqa: BLE001 - whatever stops one file must not stop the others
        stopped = f"{error!r}\n{traceback.format_exc()}"
    finally:
        rf.Model.fit = fit
    return seed, found, time.perf_counter() - began, stopped


def measure(path, seeds, steps=None, pool=None):
    """What the docs read of a run of one file: the outcome, whether each claim held, and what was measured for it. It
    runs at its own seed and at 1, 2 and so on, `seeds` in all, side by side if there is a `pool`."""
    import relflow as rf

    started = datetime.datetime.now(datetime.UTC)
    asked = [(path, seed, steps) for seed in (None, *range(1, seeds))]
    runs = (
        [job.result() for job in [pool.submit(claims, *each) for each in asked]]
        if pool
        else [claims(*each) for each in asked]
    )
    found = {}
    for _, claimed, _, _ in runs:
        for claim, measured, sign, limit in claimed:
            known = found.setdefault(claim, {"limit": limit, "sign": sign, "every": []})
            if (known["sign"], known["limit"]) != (sign, limit):
                raise ValueError(f"{path.stem}: the limit of {claim!r} is not the same at every seed")
            known["every"].append(measured)
    for claim in found.values():
        claim["value"] = claim["every"][0] if math.isfinite(claim["every"][0]) else None
    holds = {
        name: len(claim["every"]) == seeds
        and all(value < claim["limit"] if claim["sign"] == "<" else value > claim["limit"] for value in claim["every"])
        for name, claim in found.items()
    }
    stopped = [stopped for *_, stopped in runs if stopped]
    return {
        "mode": "full" if steps is None else "smoke",
        "outcome": "met" if all(holds.values()) else "not_met",
        "seed": runs[0][0],
        "seeds": [seed for seed, *_ in runs],
        "steps_override": steps,
        "started_at": started.isoformat(),
        "duration_seconds": round(sum(seconds for _, _, seconds, _ in runs), 3),
        "accelerator": "cpu" if rf.training.settle("auto") == "cpu" else "gpu",
        "threads": len(cores()),
        "checks": holds,
        "metrics": {"checks": found},
        "provenance": {
            "script_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "packages": {"relflow": rf.__version__},
        },
    } | ({"outcome": "error", "error": stopped[0]} if stopped else {})


def shown(claim):
    """What was measured for a claim, over every seed."""
    least, most = min(claim["every"]), max(claim["every"])
    return f"{least:.3g}" if len(claim["every"]) == 1 else f"{least:.3g} to {most:.3g}"


def report(path, run):
    """A run as text: its question, then every claim with what was measured and its limit."""
    lines = [f"{path.stem}  {header(path)['title']}  ({run['duration_seconds']:.0f} s)"]
    for name, claim in run["metrics"]["checks"].items():
        mark = "✓" if run["checks"][name] else "✗"
        lines.append(f"      {mark} {name:<74} {shown(claim)} {claim['sign']} {claim['limit']:g}")
    return "\n".join(lines + ([run["error"]] if "error" in run else []))


def tables(runs):
    """The results as Markdown: a table for each group, and a row for each question with what was measured for its first
    readout, or for the claims that do not hold."""
    groups = {}
    for path, run in runs.items():
        groups.setdefault(header(path)["evidence-group"], []).append((path, run))
    most = max(len(run["seeds"]) for run in runs.values())
    held = sum(run["outcome"] == "met" for run in runs.values())
    lines = [f"Every claim holds at {most} seeds in {held} of {len(runs)} files. The others are marked ✗.\n"]
    for group, files in groups.items():
        lines += [
            f"### {group}\n",
            "| | Question | Claims held | Measured, and the limit |",
            "| --- | --- | --- | --- |",
        ]
        for path, run in files:
            about, checks, claims = header(path), run["checks"], run["metrics"]["checks"]
            missed = [name for name, holds in checks.items() if not holds]
            names = missed or [about["evidence-readout"][0]["metric"][1]]
            said = "; ".join(
                f"{name}: {shown(claims[name])} {claims[name]['sign']} {claims[name]['limit']:g}" for name in names
            )
            asked = f"[{path.stem}](experiments/{path.name}) | {about['title']}"
            lines.append(f"| {asked} | {sum(checks.values())} of {len(checks)}{' ✗' if missed else ''} | {said} |")
        lines.append("")
    return "\n".join(lines)


def cores():
    """The cores this process may use: all there are, where the system does not say."""
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))


def alone(free):
    """Keep a process and every thread it starts to one core, where the system lets it."""
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {free.get()})
    for name in ("RAYON_NUM_THREADS", "POLARS_MAX_THREADS", "OMP_NUM_THREADS"):
        os.environ[name] = "1"


def main():
    parser = argparse.ArgumentParser(description="Run relflow's evidence.")
    parser.add_argument("names", nargs="*", help="such as P001; all of it when left out")
    parser.add_argument("--seeds", type=int, default=1, help="how many seeds to run each at")
    parser.add_argument("--jobs", type=int, default=1, help="how many seeds and files to run at once, a core each")
    parser.add_argument("--steps", type=int, help="stop training after this many steps, for a smoke run")
    parser.add_argument("--json", type=Path, help="also write the record that the docs read to this file")
    parser.add_argument("--readme", action="store_true", help="also write the results into evidence/README.md")
    given = parser.parse_args()
    pool = None
    if given.jobs > 1:
        context = multiprocessing.get_context("spawn")
        free = context.Queue()
        for core in cores()[: given.jobs]:
            free.put(core)
        pool = concurrent.futures.ProcessPoolExecutor(given.jobs, context, alone, (free,))
    runs = {}
    files = [
        path for path in sorted((FOLDER / "experiments").glob("P*.py")) if not given.names or path.stem in given.names
    ]
    with concurrent.futures.ThreadPoolExecutor(max(1, given.jobs)) as threads:
        for path, run in zip(files, threads.map(lambda path: measure(path, given.seeds, given.steps, pool), files)):
            runs[path] = run
            print(report(path, run), flush=True)
    if given.json:
        import relflow as rf

        for claim in (claim for run in runs.values() for claim in run["metrics"]["checks"].values()):
            claim["every"] = [value if math.isfinite(value) else None for value in claim["every"]]
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=FOLDER, capture_output=True, text=True, check=False)
        record = {"schema": 1, "version": rf.__version__, "revision": commit.stdout.strip() or "unknown", "report": {}}
        results = {path.stem: run for path, run in runs.items()}
        given.json.write_text(json.dumps(record | {"results": results}, indent=1, allow_nan=False))
    if given.readme:
        readme = FOLDER / "README.md"
        parts = re.split(r"(<!-- results -->\n|<!-- end of results -->\n)", readme.read_text(encoding="utf-8"))
        parts[2] = tables(runs) + "\n"
        readme.write_text("".join(parts), encoding="utf-8")
    failed = [path.stem for path, run in runs.items() if run["outcome"] != "met"]
    print(f"\n{len(runs) - len(failed)} of {len(runs)} hold." + (f" Not: {', '.join(failed)}." if failed else ""))
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
