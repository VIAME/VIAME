# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""`BUILTIN_PLUGIN_PACKAGES` names every package that declares something.

The runtime finds VIAME's python algorithms and processes only through that
list: a package that declares an implementation and is not on it installs,
imports and is never registered, and a pipeline naming the implementation
fails with "no such implementation" in every build. DEIMv2's trainer was
that way from the day its package was added until a wheel built with it on
was checked against the pipelines that use it.

Read from the source tree, so it needs no build: each `library/**/__init__.py`
whose declarations are not empty is a package that must be listed.
"""

import ast
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
LIBRARY = os.path.join(ROOT, "library")
DISCOVERY = os.path.join(LIBRARY, "algorithm_framework", "plugins", "discovery.py")

DECLARATIONS = ("__vital_algorithm_declarations__", "__sprokit_process_declarations__")

# Templates are copied and filled in by `viame create-plugin`; their
# placeholders are not a package.
NOT_PACKAGES = ("examples/templates/",)


def _listed():
    tree = ast.parse(open(DISCOVERY).read())
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and getattr(node.targets[0], "id", "") == "BUILTIN_PLUGIN_PACKAGES"):
            return set(ast.literal_eval(node.value))
    raise AssertionError("no BUILTIN_PLUGIN_PACKAGES in " + DISCOVERY)


def _declaring():
    for here, dirs, files in os.walk(LIBRARY):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", "tests", "tpl")]
        if "__init__.py" not in files:
            continue
        rel = os.path.relpath(here, LIBRARY).replace(os.sep, "/")
        if any(rel.startswith(p.rstrip("/")) for p in NOT_PACKAGES):
            continue
        try:
            tree = ast.parse(open(os.path.join(here, "__init__.py")).read())
        except SyntaxError:
            continue
        for node in tree.body:
            if (isinstance(node, ast.Assign)
                    and getattr(node.targets[0], "id", "") in DECLARATIONS
                    and isinstance(node.value, ast.List) and node.value.elts):
                yield "viame." + rel.replace("/", ".")
                break


def test_every_declaring_package_is_listed():
    missing = sorted(set(_declaring()) - _listed())
    assert not missing, (
        "these packages declare plugins but are not in BUILTIN_PLUGIN_PACKAGES "
        "(library/algorithm_framework/plugins/discovery.py), so nothing they "
        "declare is ever registered: %s" % missing)


def test_the_check_finds_packages():
    # A walk that found nothing would pass the test above vacuously.
    found = set(_declaring())
    assert "viame.object_detectors.rf_detr" in found
    assert "viame.object_detectors.deimv2" in found
