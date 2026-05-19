#!/usr/bin/env bash
# Run the ml_compiler, show output in terminal AND save to output.txt
# (overwrites each run). Keep output.txt open in your IDE and re-run this
# script whenever you want to see the latest result.

set -e
cd "$(dirname "$0")"
cargo run --quiet 2>&1 | tee output.txt
