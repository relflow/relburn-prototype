"""Write THIRD-PARTY-NOTICES.txt: the licenses of what relflow's wheels bundle beside its own code.

Each wheel's library links the crates that relflow depends on for its system, with the features it is built with:
pyproject's (python, serve and the defaults), and cuda where it trains on NVIDIA's cards, which also links LLVM. This
lists what any of them links, so one file serves all wheels. Each crate's own license files are copied, each text once,
after the crates that ship it. Run it again whenever Cargo.lock changes:

    python3 scripts/notices.py            write THIRD-PARTY-NOTICES.txt
    python3 scripts/notices.py --check    fail if it is out of date
"""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD-PARTY-NOTICES.txt"
# The systems that wheels are built for, and the features they are built with.
WHEELS = {
    "x86_64-unknown-linux-gnu": "python,serve,cuda",
    "aarch64-unknown-linux-gnu": "python,serve",
    "aarch64-apple-darwin": "python,serve",
    "x86_64-pc-windows-msvc": "python,serve,cuda",
}
NAMES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT", "UNLICENSE")
# LLVM's license, as rustix ships it: the LLVM bundle that llvm-sys links has no license file of its own.
LLVM_TEXT = ("rustix", "LICENSE-Apache-2.0_WITH_LLVM-exception")
# What names like a license but is none that relflow takes: zstd is offered under the BSD license or the GPL.
OTHERS = ("COPYING",)


def metadata():
    command = [
        "cargo",
        "metadata",
        "--format-version",
        "1",
        "--locked",
        "--features",
        "python,serve,cuda",
    ]
    return json.loads(subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout)


def bundled(meta):
    """The registry packages that the library of any wheel links. cargo tree without dev and build dependencies resolves
    features as a build does; cargo metadata's resolve also takes the features dev-dependencies turn on (Burn's ROCm
    backend, for one)."""
    linked = set()
    for target, features in WHEELS.items():
        command = ["cargo", "tree", "--locked", "--target", target, "--features", features]
        command += ["--edges", "no-dev,no-build", "--prefix", "none", "--format", "{p}"]
        lines = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
        linked |= {tuple(line.split()[:2]) for line in lines if line.strip()}
    packages = [
        package
        for package in meta["packages"]
        if package["source"] and (package["name"], "v" + package["version"]) in linked
    ]
    return sorted(packages, key=lambda package: (package["name"], package["version"]))


def files(package):
    """A package's license files: those named as such, also of the C libraries it holds, and the one its manifest names."""
    home = Path(package["manifest_path"]).parent
    named = [path for path in home.rglob("*") if path.is_file() and path.name.upper().startswith(NAMES)]
    texts = [path for path in named if path.suffix.lower() in ("", ".txt", ".md") or path.parent == home]
    found = {path for path in texts if path.parent == home or path.name not in OTHERS}
    if package.get("license_file"):
        found.add(home / package["license_file"])
    return sorted(found)


def swagger(meta):
    """Swagger UI's version and its NOTICE, from the archive that the server's docs page is made of."""
    (home,) = [Path(p["manifest_path"]).parent for p in meta["packages"] if p["name"] == "utoipa-swagger-ui-vendored"]
    (archive,) = home.glob("res/*.zip")
    with zipfile.ZipFile(archive) as files:
        (name,) = [name for name in files.namelist() if name.count("/") == 1 and name.endswith("/NOTICE")]
        return archive.stem.lstrip("v"), clean(files.read(name).decode())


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
    version, notice = swagger(meta)
    texts, bare = {}, []
    for package in packages:
        named = f"{package['name']} {package['version']}"
        paths = files(package)
        if not paths:
            bare.append(package)
        for path in paths:
            text = clean(path.read_text(encoding="utf-8", errors="replace"))
            place = path.relative_to(Path(package["manifest_path"]).parent)
            texts.setdefault(text, []).append(f"{named} ({place.as_posix()})")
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
        "Cargo.lock, for " + ", ".join(f"{target} ({features})" for target, features in WHEELS.items()) + ".",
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
        f"Swagger UI {version}",
        rule,
        "",
        "The server's docs page holds Swagger UI's files, under the Apache License 2.0, whose text is in LICENSE. Its notice:",
        "",
        notice,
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
