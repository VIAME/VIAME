#!/usr/bin/env python3
# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #
"""Fail when VIAME's own python imports the pre-phase-11 `kwiver` names.

`kwiver.vital.types` is `viame.types` now, and the `kwiver` package that maps
one to the other (`library/compat/kwiver`) exists for other people's code.
The wheel does not carry it, so an import of it inside VIAME works in a
desktop install and fails from `pip install viame` -- and since such imports
sit inside functions, nothing notices until a pipeline reaches one. Two came
in with merges from `main`, where `kwiver` is still the name.

    python3 tests/baseline/check_no_kwiver_imports.py [root ...]
"""

import ast
import os
import sys

ROOTS = ("library", "tools", "plugins")
# The compatibility package itself, and its tests
SKIP = (os.path.join("library", "compat"),)


def kwiver_imports(path):
    try:
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), path)
    except (SyntaxError, UnicodeDecodeError):
        return []
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        for name in names:
            if name == "kwiver" or name.startswith("kwiver."):
                found.append((node.lineno, name))
    return found


def main(argv):
    source = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    roots = argv or [os.path.join(source, r) for r in ROOTS]
    failures = []
    for root in roots:
        for directory, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            rel = os.path.relpath(directory, source)
            if any(rel == s or rel.startswith(s + os.sep) for s in SKIP):
                continue
            for name in files:
                if name.endswith(".py"):
                    path = os.path.join(directory, name)
                    for line, module in kwiver_imports(path):
                        failures.append("{}:{}: imports {}".format(
                            os.path.relpath(path, source), line, module))
    for failure in failures:
        print(failure)
    if failures:
        print("{} import(s) of `kwiver`; use the `viame.*` module it became "
              "(library/compat/kwiver/aliases.py lists each)".format(len(failures)))
        return 1
    print("no `kwiver` imports")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
