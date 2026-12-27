#!/usr/bin/env bash
# Build release wheels from a commit, HEAD or TREE's, each in the container of the oldest Linux it is for, into
# target/wheels/dist.
#
#   scripts/wheels.sh [cuda] [cpu] [arm]      all three by default
#
# cuda   x86-64 with glibc 2.34 or later (RHEL 9, Ubuntu 22.04, Debian 12): NVIDIA's cards, and the CPU where there is
#        none. No older, as the LLVM that CubeCL links was compiled on Ubuntu 22.04 and calls what glibc 2.33 brought.
# cpu    x86-64 with glibc 2.28 or later (RHEL 8): the CPU alone. pip takes it where the first does not run.
# arm    64-bit ARM with glibc 2.28 or later: the CPU alone, cross-built with zig.
#
# It needs docker. What the builds download, Rust and crates and LLVM, stays in target/wheels/cache for the next time. RUN
# prefixes docker's arguments: RUN="--cpuset-cpus 0-7" keeps a build to some cores.
set -euo pipefail
cd "$(dirname "$0")/.."

# CUDA's math functions as LLVM bitcode, from NVIDIA's own package. Its license lets an application ship this file (the
# CUDA Toolkit's EULA, attachment A), and THIRD-PARTY-NOTICES.txt says so.
NVVM=nvidia-nvvm==13.5.79
IMAGES=quay.io/pypa
declare -A IMAGE=([cuda]=$IMAGES/manylinux_2_34_x86_64 [cpu]=$IMAGES/manylinux_2_28_x86_64 [arm]=$IMAGES/manylinux_2_28_x86_64)
declare -A OPTIONS=(
    [cuda]="--features python,serve,cuda --compatibility manylinux_2_34"
    [cpu]="--features python,serve --compatibility manylinux_2_28"
    [arm]="--features python,serve --compatibility manylinux_2_28 --target aarch64-unknown-linux-gnu --zig"
)

out=target/wheels/dist
mkdir -p "$out"
read -r -a run <<<"${RUN:-}"
for kind in "${@:-cuda cpu arm}"; do for kind in $kind; do
    [ -n "${IMAGE[$kind]:-}" ] || { echo "usage: $0 [cuda] [cpu] [arm]" >&2; exit 2; }
    cache=target/wheels/cache/$kind
    rm -rf "$cache/src" && mkdir -p "$cache/src"
    git archive "${TREE:-HEAD}" | tar -x -C "$cache/src"
    started=$SECONDS
    docker run --rm "${run[@]}" --user "$(id -u):$(id -g)" -e HOME=/build -e KIND="$kind" -e NVVM="$NVVM" -e OPTIONS="${OPTIONS[$kind]}" \
        -v "$PWD/$cache:/build" -v "$PWD/$out:/out" "${IMAGE[$kind]}" bash -euc '
        export PATH=/build/.cargo/bin:/build/venv/bin:$PATH CARGO_TARGET_DIR=/build/target
        [ -x /build/venv/bin/maturin ] || /opt/python/cp312-cp312/bin/python -m venv /build/venv
        pip install -q --upgrade "maturin>=1.16,<2" ziglang cmake
        command -v rustup >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain none
        cd /build/src
        rustup show active-toolchain >/dev/null 2>&1 || rustup toolchain install
        [ $KIND = arm ] && rustup target add aarch64-unknown-linux-gnu
        if [ $KIND = cuda ]; then
            pip download -q --no-deps --only-binary :all: -d /build/nvvm "$NVVM"
            mkdir -p python/relflow/cuda/nvvm/libdevice
            python -c "
import glob, pathlib, zipfile
pack = zipfile.ZipFile(glob.glob(\"/build/nvvm/*.whl\")[0]); (name,) = [n for n in pack.namelist() if n.endswith(\"libdevice.10.bc\")]
pathlib.Path(\"python/relflow/cuda/nvvm/libdevice/libdevice.10.bc\").write_bytes(pack.read(name))"
        fi
        maturin build --locked --profile dist $OPTIONS -i python3.12 -o /out'
    echo "$kind: built in $((SECONDS - started)) s"
done; done
ls -l "$out"
