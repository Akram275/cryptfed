#!/bin/bash
# Usage: source set_pythonpath.sh
#
# Only needed when CrypTFed is NOT installed with `pip install -e .`, or when
# OpenFHE was built from source and its shared libraries are not on the
# loader path. The `openfhe` wheels from PyPI find their libraries on their own.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"

# Look for OpenFHE's lib directory, first in ./venv, then in the active Python.
# (The previous test put the glob inside quotes, so it never matched.)
OPENFHE_LIB=""
for candidate in "$SCRIPT_DIR"/venv/lib/python*/site-packages/openfhe/lib; do
    if [ -d "$candidate" ]; then
        OPENFHE_LIB="$candidate"
        break
    fi
done
if [ -z "$OPENFHE_LIB" ] && command -v python3 >/dev/null 2>&1; then
    candidate="$(python3 -c 'import os, openfhe; print(os.path.join(os.path.dirname(openfhe.__file__), "lib"))' 2>/dev/null)"
    if [ -n "$candidate" ] && [ -d "$candidate" ]; then
        OPENFHE_LIB="$candidate"
    fi
fi

echo "PYTHONPATH set for CrypTFed: $SCRIPT_DIR"
if [ -n "$OPENFHE_LIB" ]; then
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$OPENFHE_LIB"
    echo "LD_LIBRARY_PATH extended with $OPENFHE_LIB"
else
    echo "No openfhe/lib directory found; LD_LIBRARY_PATH unchanged."
fi
