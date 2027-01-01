"""Standalone entry point for the TinyNPU v2 espdl command."""

import sys

from ..__main__ import main


if __name__ == "__main__":
    main(["espdl", *sys.argv[1:]])
