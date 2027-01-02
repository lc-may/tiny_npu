"""Standalone entry point for the TinyNPU v2 tflite command."""

import sys

from ..__main__ import main


if __name__ == "__main__":
    main(["tflite", *sys.argv[1:]])
