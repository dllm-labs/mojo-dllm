#!/usr/bin/env bash
# Compile every GPU test on runners that cannot execute it.
set -eu
cd "$(dirname "$0")/.."
for file in tests/gpu/test_*.mojo; do
    name=$(basename "$file" .mojo)
    bash scripts/build.sh "$file" "build/tests/$name"
done
