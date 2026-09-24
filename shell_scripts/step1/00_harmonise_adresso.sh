#!/bin/bash

set -e

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
python3 src/harmonise_adresso.py "$@"
