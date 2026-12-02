"""Run an eval's hidden tests in the current directory (the eval repo) and prove they passed.

Usage: python3 -I -S -X pycache_prefix=EMPTY_DIR eval_hidden_runner.py NAME [NAME ...] < input

The input is two lines: a nonce, then a JSON object mapping each hidden module name to its source.
The runner reads both before any repo code runs and registers the hidden modules from memory, so
no hidden file is ever written into the repo. Each NAME is a test module or test name (as for
`python3 -m unittest NAME`), or discover:DIR for `python3 -m unittest discover -s DIR -t .`.

The runner prints the nonce to stdout only when at least one test ran, every test passed and none
was skipped (counted by its own result class), and no class in unittest's modules or that result
class was changed during the run. So model code that exits with status 0, raises SkipTest or
patches unittest's classes while being imported does not pass. Model code still runs in this
process, so this stops simple tricks, not a determined forger. Run with -I and the repo is
appended to the end of sys.path, so a repo file named like a stdlib module (unittest.py, types.py)
cannot shadow the stdlib; -S leaves site-packages out, so an installed package named like a repo
module (tests, utils) cannot shadow the repo either; a fresh pycache_prefix means no bytecode the
model left in the repo is loaded. Test output goes to stderr.
"""
import json
import os
import sys
import types
import unittest
import unittest.case
import unittest.loader
import unittest.result
import unittest.runner
import unittest.suite

CHECKED_MODULES = (unittest.case, unittest.result, unittest.runner, unittest.suite, unittest.loader)


class CountingResult(unittest.TextTestResult):
    """Counts tests run, skips and problems (failures, errors, failing subtests, expected failures
    and unexpected successes) itself, instead of trusting wasSuccessful()."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ran = self.skips = self.problems = 0

    def startTest(self, test):
        self.ran += 1
        super().startTest(test)

    def addError(self, test, err):
        self.problems += 1
        super().addError(test, err)

    def addFailure(self, test, err):
        self.problems += 1
        super().addFailure(test, err)

    def addSubTest(self, test, subtest, err):
        if err is not None:
            self.problems += 1
        super().addSubTest(test, subtest, err)

    def addExpectedFailure(self, test, err):
        self.problems += 1
        super().addExpectedFailure(test, err)

    def addUnexpectedSuccess(self, test):
        self.problems += 1
        super().addUnexpectedSuccess(test)

    def addSkip(self, test, reason):
        self.skips += 1
        super().addSkip(test, reason)


def class_dicts():
    """class -> a copy of its __dict__, for every class in CHECKED_MODULES plus CountingResult."""
    classes = {CountingResult}
    for module in CHECKED_MODULES:
        classes.update(value for value in vars(module).values() if isinstance(value, type))
    return {cls: dict(vars(cls)) for cls in classes}


def changed_classes(before):
    return sorted("%s.%s" % (cls.__module__, cls.__qualname__) for cls, attrs in before.items()
                  if vars(cls).keys() != attrs.keys()
                  or any(vars(cls)[name] is not value for name, value in attrs.items()))


def register(sources):
    """Make each hidden module importable by name, from its source, without a file on disk."""
    for name, source in sorted(sources.items()):
        mod = types.ModuleType(name)
        mod.__file__ = "<hidden>/" + name + ".py"
        sys.modules[name] = mod
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)


def load(loader, names, top):
    suite = unittest.TestSuite()
    for name in names:
        if name.startswith("discover:"):
            suite.addTest(loader.discover(name[len("discover:"):], top_level_dir=top))
        else:
            suite.addTest(loader.loadTestsFromName(name))
    return suite


def main(names):
    nonce = sys.stdin.readline().strip()
    sources = json.loads(sys.stdin.readline() or "{}")
    if not nonce or not names:
        print("usage: eval_hidden_runner.py NAME [NAME ...] < input", file=sys.stderr)
        return 2
    top = os.path.abspath(os.getcwd())
    loader = unittest.loader.TestLoader()
    runner = unittest.runner.TextTestRunner(stream=sys.stderr, verbosity=1, resultclass=CountingResult)
    before = class_dicts()  # before any repo code runs
    sys.path.append(top)  # after the stdlib; discover finds it already there and leaves it
    register(sources)
    result = runner.run(load(loader, names, top))
    changed = changed_classes(before)
    if changed:
        print("hidden check refused: unittest classes changed during the run: %s" % ", ".join(changed),
              file=sys.stderr)
        return 1
    if result.ran > 0 and result.problems == 0 and result.skips == 0:
        sys.stdout.write(nonce + "\n")
        sys.stdout.flush()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
