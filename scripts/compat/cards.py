"""Run check.py with the CUDA wheel on Modal's cards, a container for each. It costs money: the table below has the prices.

    modal run scripts/compat/cards.py --cards T4,L4
    modal run scripts/compat/cards.py --cards L40S,RTX-PRO-6000 --extras speed,memory --keep
    modal run scripts/compat/cards.py --cards T4:2 --extras two,starve

`--extras` are check.py's. `--keep` carries the kernels a card compiled to its next container through a Volume. They are
copied in and out, because CubeCL's store needs a local disk: on the Volume itself it keeps nothing, and says nothing.
A container ends with its one check, after half an hour at the latest. Lines of results go to target/compat/cards.jsonl.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

# Dollars a second for the card alone, 2026-12-24 (`modal billing rates`).
CARDS = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "L40S": 0.000553,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "RTX-PRO-6000": 0.000942,
    "H100": 0.001192,
    "H200": 0.001386,
    "B200": 0.002081,
    "B300": 0.002497,
    "T4:2": 0.000300,
    "L4:2": 0.000412,
}
CORES, GIB = 8, 16
HOST = CORES * 0.0000131 + GIB * 0.00000222
ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/")

app = modal.App("relflow-compat")
volume = modal.Volume.from_name("relflow-compat-kernels", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    wheel = next((ROOT / "target/wheels/dist").glob("*manylinux_2_34_x86_64.whl"))
    image = (
        image.add_local_file(wheel, f"/wheels/{wheel.name}", copy=True)
        .uv_pip_install(f"/wheels/{wheel.name}")
        .add_local_file(ROOT / "scripts/compat/check.py", "/check.py")
    )


def check(extras: list[str], kept: str | None) -> dict:
    """The check, and once more without extras on the kernels it compiled."""
    home, began = Path("/tmp/home"), time.time()
    # CubeCL's kernels, and what NVIDIA's driver made of them for this card.
    stores = [(home / ".cache/cubecl", Path(f"/kernels/{kept}/cubecl")), (home / ".nv", Path(f"/kernels/{kept}/nv"))]
    for here, there in stores if kept else []:
        if there.exists():
            shutil.copytree(there, here)

    def run(*arguments: str) -> dict:
        home.mkdir(exist_ok=True)
        command = [sys.executable, "/check.py", "cuda:0", "2000", *arguments]
        env = os.environ | {"HOME": str(home)}
        ran = subprocess.run(command, check=False, capture_output=True, text=True, env=env, cwd="/tmp")
        said = [line for line in ran.stdout.splitlines() if line.startswith("RESULT ")]
        found = json.loads(said[-1][7:]) if said else {"ok": False, "at": "start", "error": f"exit {ran.returncode}"}
        return found if found["ok"] else found | {"stderr": ran.stderr[-3000:]}

    first = run(*extras)
    again = run() if first["ok"] else None
    for here, there in stores if kept else []:
        if here.exists():
            shutil.copytree(here, there, dirs_exist_ok=True)
    volume.commit()
    return {"first": first, "again": again, "seconds": round(time.time() - began, 1)}


FUNCTIONS = {
    card: app.function(
        name="check-" + card.lower().replace(":", "x"),
        image=image,
        gpu=card,
        cpu=CORES,
        memory=GIB * 1024,
        timeout=1800,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        volumes={"/kernels": volume},
    )(check)
    for card in CARDS
}


@app.local_entrypoint()
def main(cards: str = "T4,L4", extras: str = "", keep: bool = False):
    wanted, asked = [extra for extra in extras.split(",") if extra], cards.split(",")
    calls = {card: FUNCTIONS[card].spawn(wanted, card.partition(":")[0] if keep else None) for card in asked}
    log, spent = ROOT / "target/compat/cards.jsonl", 0.0
    log.parent.mkdir(parents=True, exist_ok=True)
    for card, call in calls.items():
        found = call.get()
        first, again, cost = found["first"], found["again"], found["seconds"] * (CARDS[card] + HOST)
        spent += cost
        with log.open("a") as lines:
            lines.write(
                json.dumps({"when": time.strftime("%F %T"), "asked": card, "dollars": round(cost, 3), **found}) + "\n"
            )
        ok = first["ok"] and again["ok"]
        fits = f"first fit {first['seconds'].get('fit')} s, then {again['seconds']['fit'] if again else None} s"
        more = {key: first[key] for key in ("rows a second", "split", "cards", "starved", "held") if key in first}
        print(
            f"{card:13} {'ok' if ok else 'FAILED at ' + first['at']} | {first['card']} | {fits} | {more} | ${cost:.2f}"
        )
        if not ok:
            print(f"    {first.get('error')}")
    print(f"about ${spent:.2f}")
