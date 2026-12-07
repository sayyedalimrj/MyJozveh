"""Builds the native engine for a standalone build: the same build as the Models page, written to a chosen folder.
Usage: python tools/build_engine.py dist/tinyasr_data
The result is <folder>/engine-src/target/release/<library>, the place the frozen app looks in, so the folder is
packed next to the executable (.github/workflows/release.yml)."""
import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tinyasr_core as core


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    core.ROOT = Path(sys.argv[1]).resolve()
    core.SRC = core.ROOT / 'engine-src'
    core.LIB = core.SRC / 'target' / 'release' / core.LIBNAME
    core.build_engine()
    # Load it here: a library with a dependency missing on this system would fail on the user's machine instead.
    ctypes.CDLL(str(core.LIB))
    print(core.LIB)


if __name__ == '__main__':
    main()
