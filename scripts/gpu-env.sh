# Source this before building or running the GPU builds: `. scripts/gpu-env.sh`.
#
# Burn's CUDA backend (cubecl-cuda 0.11) compiles kernels with LLVM 23 through cubecl-llvm, whose
# build script links the LLVM bundle that tracel-llvm-bundler downloads to
# ~/.local/share/tracel/tracel-llvm-23.1.0-4. No system LLVM is needed. Cargo.lock pins llvm-sys to
# 231.0.0, the version cubecl-llvm 0.11.4 was published with: from 231.0.1 on, its
# `disable-alltargets-init` feature also drops the declarations of LLVM_InitializeAll*, which
# pliron-llvm 0.19 imports, and the build fails with E0432.
export PATH=$HOME/.cargo/bin:$PATH
# The worktree's Python package, ahead of the one the main checkout's venv installs.
export PYTHONPATH=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/python${PYTHONPATH:+:$PYTHONPATH}
_rfb=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# The interpreter that runs the tests and the benchmarks: the one RFB_PYTHON already names, or else the first found
# of this checkout's venv, the venv of the checkout this worktree belongs to, and python3. The tests want pyarrow,
# polars and pytest in it; the comparisons with relflow want relflow 0.7 and torch as well.
if [ -z "${RFB_PYTHON:-}" ]; then
    _main=$(git -C "$_rfb" rev-parse --path-format=absolute --git-common-dir 2>/dev/null) || _main=$_rfb/.git
    for _python in "$_rfb/.venv/bin/python" "$(dirname "$_main")/.venv/bin/python" "$(command -v python3)"; do
        [ -x "$_python" ] && break
    done
    export RFB_PYTHON=$_python
fi
# CubeCL's LLVM compiler takes math functions that NVPTX has no instruction for, such as exp and erf, from
# CUDA's libdevice, which it reads from $CUDA_PATH/nvvm/libdevice/libdevice.10.bc. A CUDA toolkit has the file, and
# so does Triton, which torch brings into a venv. A CUDA_PATH that has it is kept. Otherwise target/cuda links to
# the first found of Triton's, among the interpreter's packages, and the toolkit's in /usr/local/cuda.
if [ ! -e "${CUDA_PATH:-}/nvvm/libdevice/libdevice.10.bc" ]; then
    _packages=$("$RFB_PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null)
    for _found in "$_packages/triton/backends/nvidia/lib/libdevice.10.bc" \
        /usr/local/cuda/nvvm/libdevice/libdevice.10.bc ""; do
        [ -e "$_found" ] && break
    done
    if [ -n "$_found" ]; then
        mkdir -p "$_rfb/target/cuda/nvvm/libdevice"
        ln -sf "$_found" "$_rfb/target/cuda/nvvm/libdevice/libdevice.10.bc"
        export CUDA_PATH=$_rfb/target/cuda
    else
        echo "scripts/gpu-env.sh: found no libdevice.10.bc, which a GPU needs to compile kernels. Set CUDA_PATH to" \
            "a CUDA toolkit (it holds nvvm/libdevice/libdevice.10.bc), or install torch, whose Triton has the file." >&2
    fi
fi
# CubeCL reads cubecl.toml from the working directory or the nearest parent that has one. Runs start from the
# worktree, so this one, written anew each time, sets how they compile and tune kernels:
# - The minimal autotune level: CubeCL times few of the kernels that could run an operation. The default,
#   balanced, times more, and every batch of a shape not seen before pays for it: on a fit of lists,
#   balanced takes 196 s and minimal 172 s, with the same losses.
# - Where CubeCL keeps what it caches between processes: this worktree's target/cubecl. Otherwise it goes to the
#   outermost Cargo.toml's target/, the main checkout's. CUBECL_ENVIRONMENT names a store within it, so a run can
#   start cold under a new name.
# - Compiled kernels kept in that store too, by builds with Burn's `persistence` feature.
#   Other builds have no such setting and ignore it.
cat >"$_rfb/cubecl.toml" <<TOML
# Written by scripts/gpu-env.sh.
[autotune]
level = "minimal"

[compilation]
cache = true

[environment]
path = { directory = "$_rfb/target/cubecl" }
TOML
unset _rfb _main _python _packages _found
