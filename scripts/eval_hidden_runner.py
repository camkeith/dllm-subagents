"""Run an eval's hidden tests in the current directory (the eval repo) and prove they passed.

Usage: python3 -I -S eval_hidden_runner.py NAME [NAME ...] < nonce

Each NAME is a test module or test name (as for `python3 -m unittest NAME`), or discover:DIR for
`python3 -m unittest discover -s DIR -t .`. The runner reads a nonce from stdin before any repo
code runs and prints it to stdout only when at least one test ran, every test passed and none was
skipped, so model code that exits with status 0 (or raises SkipTest) while being imported does not
pass. Run with -I and the repo is appended to the end of sys.path, so a repo file named like a
stdlib module (unittest.py, types.py) cannot shadow the stdlib; -S leaves site-packages out, so an
installed package named like a repo module (tests, utils) cannot shadow the repo either. Test output
goes to stderr.
"""
import os
import sys
import unittest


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
    if not nonce or not names:
        print("usage: eval_hidden_runner.py NAME [NAME ...] < nonce", file=sys.stderr)
        return 2
    top = os.path.abspath(os.getcwd())
    sys.path.append(top)  # after the stdlib; discover finds it already there and leaves it
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(load(names, top))
    if result.wasSuccessful() and result.testsRun > 0 and not result.skipped:
        sys.stdout.write(nonce + "\n")
        sys.stdout.flush()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
