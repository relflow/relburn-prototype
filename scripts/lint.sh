#!/usr/bin/env bash
# Check the code without running it: formatting, clippy over the builds there are, the links of the docs, and ruff. Any
# warning fails.
#
#   scripts/lint.sh
#
# Builds go to CARGO_TARGET_DIR, by default target/lint, apart from everyday ones. RUN prefixes every cargo command:
# RUN="taskset -c 12-19" pins them to some cores.
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-target/lint}
read -r -a run <<<"${RUN:-}"

cargo fmt --all --check
# The library alone, a build that serves, what a wheel for the CPU holds, and one for a card.
for features in "" serve cloud,python,serve cloud,python,serve,cuda; do
    echo "clippy: ${features:-no features}"
    "${run[@]}" cargo clippy --release --no-default-features --features "$features" --all-targets -- -D warnings
done
echo "docs"
RUSTDOCFLAGS="-D warnings -A rustdoc::private_intra_doc_links" "${run[@]}" cargo doc --release --features serve,cuda --no-deps \
    --lib --document-private-items
ruff check python tests/python scripts evidence
ruff format --check python tests/python evidence
