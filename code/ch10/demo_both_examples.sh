#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

echo "Chapter 10 device memory pipeline"
make test

echo "Chapter 10 storage read"
make test-gds
