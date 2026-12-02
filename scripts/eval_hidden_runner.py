"""Run an eval's hidden tests in the current directory (the eval repo) and prove they passed.

Usage: python3 -I -S -X pycache_prefix=EMPTY_DIR eval_hidden_runner.py NAME [NAME ...] < input

The input is two lines: a nonce, then a JSON object mapping each hidden module name to its source.
The runner reads both before any repo code runs and registers the hidden modules from memory, so
no hidden file is ever written into the repo. Each NAME is a test module or test name (as for
`python3 -m unittest NAME`), or discover:DIR for `python3 -m unittest discover -s DIR -t .`. The
runner prints the nonce to stdout only when at least one test ran, every test passed and none was
skipped, so model code that exits with status 0 (or raises SkipTest) while being imported does not
pass. Run with -I and the repo is appended to the end of sys.path, so a repo file named like a
stdlib module (unittest.py, types.py) cannot shadow the stdlib; -S leaves site-packages out, so an
installed package named like a repo module (tests, utils) cannot shadow the repo either; a fresh
pycache_prefix means no bytecode the model left in the repo is loaded. Test output goes to stderr.
"""
import json
import os
import sys
import types
import unittest


def register(sources):
    """Make each hidden module importable by name, from its source, without a file on disk."""
    for name, source in sorted(sources.items()):
        mod = types.ModuleType(name)
        mod.__file__ = "<hidden>/" + name + ".py"
        sys.modules[name] = mod
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)


def load(names, top):
    suite = unittest.TestSuite()
    for name in names:
        if name.startswith("discover:"):
            suite.addTest(unittest.defaultTestLoader.discover(name[len("discover:"):], top_level_dir=top))
        else:
            suite.addTest(unittest.defaultTestLoader.loadTestsFromName(name))
    return suite


def main(names):
    nonce = sys.stdin.readline().strip()
    sources = json.loads(sys.stdin.readline() or "{}")
    if not nonce or not names:
        print("usage: eval_hidden_runner.py NAME [NAME ...] < input", file=sys.stderr)
        return 2
    top = os.path.abspath(os.getcwd())
    sys.path.append(top)  # after the stdlib; discover finds it already there and leaves it
    register(sources)
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(load(names, top))
    if result.wasSuccessful() and result.testsRun > 0 and not result.skipped:
        sys.stdout.write(nonce + "\n")
        sys.stdout.flush()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
