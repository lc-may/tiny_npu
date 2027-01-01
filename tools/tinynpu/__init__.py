"""Keep the original TinyNPU CLI and imports on v1."""

from . import v1 as _v1

__version__ = _v1.__version__
# Resolve versioned packages here first. Legacy modules, including __main__,
# then resolve from v1 without importing the optional ONNX dependencies.
__path__.extend(_v1.__path__)
