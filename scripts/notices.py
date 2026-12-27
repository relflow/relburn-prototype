"""Write THIRD-PARTY-NOTICES.txt: the licenses of what relflow's wheels bundle beside its own code.

The wheels' library links the crates relflow depends on for x86_64 Linux, with the features the wheels are built
with: pyproject's (python, serve and the defaults), and cuda for the CUDA wheel, which also links LLVM. This lists
them all, so one file serves both wheels. Each crate's own license files are copied, each text once, after the crates
that ship it. Run it again whenever Cargo.lock changes:

    python3 scripts/notices.py            write THIRD-PARTY-NOTICES.txt
    python3 scripts/notices.py --check    fail if it is out of date
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD-PARTY-NOTICES.txt"
FEATURES = "python,serve,cuda"
TARGET = "x86_64-unknown-linux-gnu"
NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE")
# LLVM's license, as rustix ships it: the LLVM bundle that llvm-sys links has no license file of its own.
LLVM_TEXT = ("rustix", "LICENSE-Apache-2.0_WITH_LLVM-exception")


def metadata():
    command = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--locked",
        "--filter-platform",
        TARGET,
        "--features",
        FEATURES,
    ]
    return json.loads(subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def bundled(meta):
    """The registry packages the library links. cargo tree without dev and build dependencies resolves features as a
    build does; cargo metadata's resolve also takes the features dev-dependencies turn on (Burn's ROCm backend,
    for one)."""
    command = [
        "cargo",
        "tree",
        "--locked",
        "--target",
        TARGET,
        "--features",
        FEATURES,
        "--edges",
        "no-dev,no-build",
        "--prefix",
        "none",
        "--format",
        "{p}",
    ]
    lines = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    linked = {tuple(line.split()[:2]) for line in lines if line.strip()}
    packages = [
        package
        for package in meta["packages"]
        if package["source"] and (package["name"], "v" + package["version"]) in linked
    ]
    return sorted(packages, key=lambda package: (package["name"], package["version"]))


def files(package):
    """A package's license files: those named as such at its top, and the one its manifest names."""
    home = Path(package["manifest_path"]).parent
    found = {path for path in home.iterdir() if path.is_file() and path.name.upper().startswith(NAMES)}
    if package.get("license_file"):
        found.add(home / package["license_file"])
    return sorted(found)


def clean(text):
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def notices():
    meta = metadata()
    packages = bundled(meta)
    texts, bare = {}, []
    for package in packages:
        named = f"{package['name']} {package['version']}"
        paths = files(package)
        if not paths:
            bare.append(package)
        for path in paths:
            text = clean(path.read_text(encoding="utf-8", errors="replace"))
            texts.setdefault(text, []).append(f"{named} ({path.name})")
    llvm = next(
        (
            Path(package["manifest_path"]).parent / LLVM_TEXT[1]
            for package in packages
            if package["name"] == LLVM_TEXT[0]
        ),
        None,
    )
    assert llvm is not None and llvm.exists(), "rustix's copy of LLVM's license is gone: find another"
    rule = "=" * 100
    out = [
        "Third-party notices for relflow",
        "",
        "relflow's wheels bundle, beside its own code, the vocabulary and the libraries below. The CPU wheel holds",
        "the crates its features need, and the CUDA wheel holds them all and LLVM. Written by scripts/notices.py from",
        f"Cargo.lock, for {TARGET} with the features {FEATURES} and the defaults.",
        "",
        rule,
        "The WordPiece vocabulary (assets/wordpiece.json)",
        rule,
        "",
        "bert-base-uncased's WordPiece vocabulary and tokenizer, as sentence-transformers/all-MiniLM-L6-v2 publishes them",
        "(revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41), under the Apache License 2.0, whose text is in LICENSE.",
        "Changed: upgraded to the tokenizers 2.0 form, with truncation and padding removed (assets/README.md).",
        "",
        rule,
        "LLVM (the CUDA wheel)",
        rule,
        "",
        "The CUDA wheel links LLVM 23.1 (tracel-llvm 23.1.0-4, through llvm-sys and cubecl-llvm), under the Apache",
        "License v2.0 with LLVM Exceptions:",
        "",
        clean(llvm.read_text(encoding="utf-8")),
        "",
        rule,
        "NVIDIA Common Device Math Functions Library (the CUDA wheel)",
        rule,
        "",
        "The CUDA wheel holds libdevice.10.bc as NVIDIA ships it, in its nvidia-nvvm package. It is NVIDIA's, under the End",
        "User License Agreement of the CUDA Toolkit, whose Attachment A lists it among the files that an application may",
        "distribute: https://docs.nvidia.com/cuda/eula/index.html",
        "",
        rule,
        f"Crates ({len(packages)})",
        rule,
        "",
    ]
    for package in packages:
        where = package.get("repository") or "crates.io"
        out.append(f"{package['name']} {package['version']}: {package['license'] or 'see its license file'}; {where}")
    if bare:
        out += [
            "",
            "These ship no license file. Those that offer Apache-2.0 are taken under it, whose text is in",
            "LICENSE; the others' licenses are among the texts below, by name, and their copyright their authors':",
        ]
        out += [
            f"  {package['name']} {package['version']}: {package['license']}; by "
            f"{', '.join(package['authors']) or 'its authors'}"
            for package in bare
        ]
    out += ["", rule, "License texts, each once, after the crates that ship it", rule]
    for text, shippers in sorted(texts.items(), key=lambda item: item[1][0]):
        out += ["", "-" * 100, "Shipped by: " + ", ".join(shippers), "-" * 100, "", text]
    return "\n".join(out) + "\n"


def main():
    text = notices()
    if sys.argv[1:] == ["--check"]:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            sys.exit(f"{OUT.name} is out of date: run python3 scripts/notices.py")
        print(f"{OUT.name} is up to date")
        return
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.name}: {len(text.encode()) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
