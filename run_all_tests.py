#!/usr/bin/env python3
"""
Self-contained test runner for IsoGraph Role C.

Runs all unit + integration tests without requiring pytest or package install.
Usage:
    cd d:\\NIPS\\Graph
    python C/run_all_tests.py
"""

import importlib
import os
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PASSED = 0
FAILED = 0
SKIPPED = 0


def run_test(name, fn):
    global PASSED, FAILED, SKIPPED
    try:
        fn()
        PASSED += 1
        print(f"  PASS  {name}")
    except Exception as exc:
        FAILED += 1
        print(f"  FAIL  {name}")
        traceback.print_exc()
        print()


def run_module_tests(mod_path: str):
    """Import a test module and run all test_* functions in it."""
    print(f"\n{'='*60}")
    print(f"  {mod_path}")
    print(f"{'='*60}")
    try:
        mod = importlib.import_module(mod_path)
    except Exception:
        print(f"  ERROR importing {mod_path}:")
        traceback.print_exc()
        return

    tests = sorted(
        [(name, obj) for name, obj in vars(mod).items()
         if name.startswith("test_") and callable(obj)]
    )
    for name, fn in tests:
        run_test(f"{mod_path}::{name}", fn)


# ===================================================================
# Run
# ===================================================================
if __name__ == "__main__":
    print("IsoGraph Role C — Full Test Suite")
    print(f"Working directory: {os.getcwd()}")
    print(f"Python: {sys.executable}  ({sys.version})")

    # Check critical dependencies
    missing = []
    for pkg in ["numpy", "pydantic"]:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"\n!! Missing required packages: {', '.join(missing)}")
        print("   Install with:  pip install " + " ".join(missing))
        sys.exit(1)

    # Optional: warn about POT / scipy
    for pkg, label in [("ot", "POT"), ("scipy", "scipy")]:
        try:
            importlib.import_module(pkg)
        except ImportError:
            print(f"  WARN  {label} not installed — will use fallback")

    run_module_tests("C.tests.test_fgw")
    run_module_tests("C.tests.test_dgr")
    run_module_tests("C.tests.test_integration")

    print(f"\n{'='*60}")
    print(f"  Results:  {PASSED} passed,  {FAILED} failed")
    print(f"{'='*60}")
    sys.exit(1 if FAILED else 0)
