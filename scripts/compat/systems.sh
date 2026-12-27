#!/usr/bin/env bash
# Run check.py on wheels in clean Linux systems, each a container with nothing installed: a line for each place.
#
#   scripts/compat/systems.sh [FOLDER]         the wheels in FOLDER, target/wheels/dist by default
#
# uv picks the wheel as pip would, from the folder, and brings the Python to run it. PLACES names other places than the ones
# below, as "image|python image|python". It needs docker, and prints the check's own line to target/compat/.
set -uo pipefail
cd "$(dirname "$0")/../.."

wheels=$(realpath "${1:-target/wheels/dist}")
# By its version, as pip and uv take a release candidate only when it is asked for.
version=$(basename "$(find "$wheels" -name 'relflow-*.whl' | head -n 1)" | cut -d- -f2)
read -r -a places <<<"${PLACES:-redhat/ubi8-minimal|3.12 almalinux:9|3.13 amazonlinux:2023|3.12 ubuntu:22.04|3.12 ubuntu:24.04|3.13 ubuntu:26.04|3.15 debian:12-slim|3.12 debian:13-slim|3.14 fedora:latest|3.15}"
kept=$PWD/target/compat
mkdir -p "$kept/cache"
if [ ! -x "$kept/uv" ]; then
    box=$(docker create ghcr.io/astral-sh/uv:latest) && docker cp -q "$box:/uv" "$kept/uv" && docker rm "$box" >/dev/null
fi
failed=0
for place in "${places[@]}"; do
    image=${place%%|*} python=${place#*|} log=$kept/$(tr '/:|' '___' <<<"$place").log
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp/home -e UV_CACHE_DIR=/cache/uv -e UV_LINK_MODE=copy \
        -e UV_PYTHON_INSTALL_DIR=/cache/python -v "$kept/uv:/uv:ro" -v "$kept/cache:/cache" -v "$wheels:/wheels:ro" \
        -v "$PWD/scripts/compat/check.py:/check.py:ro" "$image" sh -c "/uv venv -q --python $python /tmp/venv \
        && /uv pip install -q --python /tmp/venv/bin/python --find-links /wheels relflow==$version \
        && /tmp/venv/bin/python /check.py auto" >"$log" 2>&1 || failed=1
    said=$(grep '^RESULT ' "$log" | tail -1)
    if [ -n "$said" ]; then
        python3 -c '
import json, sys
found = json.loads(sys.argv[2][len("RESULT "):])
held = "ok" if found["ok"] else "FAILED at " + found["at"]
print("{:28} {:6} {:40} {:11} {}".format(sys.argv[1], held, found["system"], found["libc"], found.get("error", "")[:200]))
' "$place" "$said"
    else
        printf '%-28s FAILED %s\n' "$place" "$(tail -n 2 "$log" | tr '\n' ' ' | cut -c1-240)"
    fi
done
exit $failed
