#!/usr/bin/env bash
# Run check.py on the wheel for 64-bit ARM on an x86-64 machine: in Debian 12 for ARM, with qemu in place of the
# processor. It takes about four minutes on eight cores.
#
#   scripts/compat/arm.sh [FOLDER]         the wheels in FOLDER, target/wheels/dist by default
#
# It needs docker, which emulates nothing by itself here: a container unpacks the ARM system and runs its Python through
# qemu. RUN prefixes docker's arguments, as in scripts/wheels.sh. It prints the check's own line.
set -euo pipefail
cd "$(dirname "$0")/../.."

wheels=$(realpath "${1:-target/wheels/dist}")
# By its version, as pip and uv take a release candidate only when it is asked for.
version=$(basename "$(find "$wheels" -name 'relflow-*.whl' | head -n 1)" | cut -d- -f2)
kept=$PWD/target/compat
image=arm64v8/python:3.12-slim-bookworm
read -r -a run <<<"${RUN:-}"
rm -rf "$kept/arm" && mkdir -p "$kept/arm"
if [ ! -x "$kept/uv" ]; then
    box=$(docker create ghcr.io/astral-sh/uv:latest) && docker cp -q "$box:/uv" "$kept/uv" && docker rm "$box" >/dev/null
fi
docker pull -q --platform linux/arm64 "$image" >/dev/null
box=$(docker create --platform linux/arm64 "$image") && docker export "$box" -o "$kept/arm/system.tar" && docker rm "$box" >/dev/null
"$kept/uv" pip install -q --python-platform aarch64-manylinux_2_28 --python-version 3.12 --only-binary :all: \
    --target "$kept/arm/packages" --find-links "$wheels" "relflow==$version"
docker run --rm "${run[@]}" -v "$kept/arm:/given:ro" -v "$PWD/scripts/compat/check.py:/check.py:ro" ubuntu:24.04 bash -euc '
    (apt-get update && apt-get install -y qemu-user-static) >/dev/null 2>&1
    mkdir /arm && tar xf /given/system.tar -C /arm
    cp -r /given/packages /arm/packages && cp /check.py /usr/bin/qemu-aarch64-static /arm/
    chroot /arm /qemu-aarch64-static -cpu max -E PYTHONPATH=/packages -E HOME=/tmp /usr/local/bin/python3.12 /check.py cpu' |
    tee "$kept/arm.log" | grep '^RESULT '
grep -q '^RESULT {"ok": true' "$kept/arm.log"
