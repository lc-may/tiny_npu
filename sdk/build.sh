#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/fpga-tools/rv-gcc10/usr/bin:$PATH"
make "$@"
