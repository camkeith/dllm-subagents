"""Run an eval's hidden tests in the current directory (the eval repo) and prove they passed.

Usage: PYTHON -I -S -X pycache_prefix=EMPTY_DIR eval_hidden_runner.py NAME [NAME ...] < input

The input is three lines: a nonce, a JSON object mapping each hidden module name to its source,
and a JSON list of the hidden tests' ids. The runner reads them before any repo code runs and
registers the hidden modules from memory, so no hidden file is ever written into the repo. Each
NAME is a hidden module (loaded from the module object the runner made, never through
sys.modules), a repo test module or test name (as for `python3 -m unittest NAME`), or discover:DIR
for `python3 -m unittest discover -s DIR -t .`.

Its first action is to cap the size of any file it writes at FILE_LIMIT; next it duplicates its
stdout descriptor. It writes the nonce to that descriptor, then leaves with os._exit(0) (so no exit
handler the model registered runs after it), only when all of these hold:

- its own result class counted a success for every expected hidden test id and for every test it
  loaded (at least one), with no failure, error or skip. A skip anywhere in the graded suite fails
  the case, in a test the model wrote too: that is deliberate, since raising SkipTest from model
  code is an easy way to fake a pass;
- the suite was built from objects bound before any model code ran: the hidden modules it made,
  the stdlib TestSuite class, its loader, and its checker with every builtin the checker uses;
- compared before and after the run, no function, class or other descriptor in unittest's modules
  and classes, in builtins, in its result class or in the hidden test classes was replaced, added
  or removed, and no function there got another __code__, __defaults__ or __kwdefaults__. A change
  undone before the run ends is not seen. Plain data such as `TestCase.maxDiff = None`, and the
  hidden modules' other functions and data, are not compared.

It is started with -I and the repo appended to the end of sys.path, so a repo file named like a
stdlib module (unittest.py, types.py) cannot shadow the stdlib; with -S, so an installed package
named like a repo module (tests, utils) cannot shadow the repo either; with a fresh pycache_prefix,
so no __pycache__ the model left in the repo is read; and it puts a path hook first that makes
every directory under the repo import from .py source only, so neither a .pyc outside __pycache__
(which imports with no source next to it) nor an extension module stands in for a module, also
through a symlinked directory. The harness starts it with its own interpreter, not a python3 from
PATH. Test output goes to stderr.

This stops accidental and naive passes, not model code written to beat the runner: that code runs
in this process and can, for example, read the nonce from the runner's frames. Real isolation
would stop it.
"""
import builtins
import importlib.machinery
import json
import os
import resource
import sys
import types
import unittest
import unittest.case
import unittest.loader
import unittest.result
import unittest.runner
import unittest.suite

CHECKED_MODULES = (unittest.case, unittest.result, unittest.runner, unittest.suite, unittest.loader)
FILE_LIMIT = 64 << 20  # RLIMIT_FSIZE: no file the runner or the tests write grows past this


class CountingResult(unittest.TextTestResult):
    """Counts tests run, successes, skips and problems (failures, errors, failing subtests,
    expected failures and unexpected successes) itself, instead of trusting wasSuccessful()."""

    def __init__(self, *args, _set=set, **kwargs):  # set bound at import, not looked up later
        super().__init__(*args, **kwargs)
        self.ran = self.successes = self.skips = self.problems = 0
        self.passed_ids = _set()

    def startTest(self, test):
        self.ran += 1
        super().startTest(test)

    def addSuccess(self, test):
        self.successes += 1
        self.passed_ids.add(test.id())
        super().addSuccess(test)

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


def make_checks(_any=any, _vars=vars, _callable=callable, _hasattr=hasattr, _type=type,
                _isinstance=isinstance, _sorted=sorted, _getattr=getattr, _tuple=tuple, _list=list,
                _ModuleType=types.ModuleType, _FunctionType=types.FunctionType):
    """(snapshot, changed), with every builtin and type they use bound here, when the runner is
    imported, so repo code that later rebinds a builtin or one of this module's names cannot
    change how they decide."""

    def is_code(value):
        """A function, method, class or other descriptor (classmethod, staticmethod, property):
        what a patch that forges a pass replaces. Plain data (maxDiff = None) is not."""
        return _callable(value) or _hasattr(_type(value), "__get__")

    def functions(value):
        """(function, its __code__, __defaults__, __kwdefaults__) for value and for the functions
        inside it (a classmethod's or staticmethod's __func__, a property's fget, fset, fdel), so
        code swapped into an unchanged function object is seen too."""
        return _tuple((f, f.__code__, f.__defaults__, f.__kwdefaults__)
                      for f in (value, _getattr(value, "__func__", None), _getattr(value, "fget", None),
                                _getattr(value, "fset", None), _getattr(value, "fdel", None))
                      if _isinstance(f, _FunctionType))

    def snapshot(modules, extra=(), defined_in=()):
        """Each module in modules, each class in them, each class in extra and each class defined in
        a module of defined_in -> its namespace's code entries, each with functions(entry)."""
        owners = _list(extra)
        for module in modules:
            owners.append(module)
            owners.extend(value for value in _vars(module).values() if _isinstance(value, _type))
        for module in defined_in:
            owners.extend(value for value in _vars(module).values()
                          if _isinstance(value, _type) and value.__module__ == module.__name__)
        return {owner: {name: (value, functions(value)) for name, value in _vars(owner).items()
                        if is_code(value)}
                for owner in owners}

    def changed(before):
        """Owners in which a code entry was added, removed or replaced by other code, or one of its
        functions got another __code__, __defaults__ or __kwdefaults__. Replacing an entry with
        plain data (sortTestMethodsUsing = None) is allowed: calling it would fail, not pass."""
        out = []
        for owner, code in before.items():
            now = _vars(owner)
            if _any(name not in now or (is_code(now[name]) and now[name] is not value)
                    or _any(f.__code__ is not c or f.__defaults__ is not d or f.__kwdefaults__ is not k
                            for f, c, d, k in funcs)
                    for name, (value, funcs) in code.items()) or _any(
                        is_code(value) and name not in code for name, value in now.items()):
                out.append(owner.__name__ if _isinstance(owner, _ModuleType)
                           else "%s.%s" % (owner.__module__, owner.__qualname__))
        return _sorted(out)

    return snapshot, changed


def source_only_hook(top, _abspath=os.path.abspath, _sep=os.sep,
                     _FileFinder=importlib.machinery.FileFinder,
                     _details=(importlib.machinery.SourceFileLoader, importlib.machinery.SOURCE_SUFFIXES)):
    """A sys.path_hooks entry: for top and every directory under it (by path, so also through a
    symlinked directory), a finder that imports .py files only, never a sourceless .pyc or an
    extension module. Any other path raises ImportError, so the usual hooks handle it."""
    def hook(path):
        path = _abspath(path)
        if path != top and not path.startswith(top + _sep):
            raise ImportError("not under the repo: %s" % path)
        return _FileFinder(path, _details)
    return hook


def register(sources):
    """Make each hidden module importable by name, from its source, without a file on disk.
    Returns {name: module}: the hidden tests are loaded from these objects, so model code that
    replaces a module in sys.modules cannot change what is graded."""
    hidden = {}
    for name, source in sorted(sources.items()):
        mod = types.ModuleType(name)
        mod.__file__ = "<hidden>/" + name + ".py"
        sys.modules[name] = mod
        hidden[name] = mod
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)
    return hidden


def load(loader, names, top, hidden, suite_class=unittest.suite.TestSuite):
    """The suite to grade. suite_class is bound when the runner is imported, so repo code that
    rebinds unittest.TestSuite cannot supply it."""
    suite = suite_class()
    for name in names:
        if name in hidden:
            suite.addTest(loader.loadTestsFromModule(hidden[name]))
        elif name.startswith("discover:"):
            suite.addTest(loader.discover(name.partition(":")[2], top_level_dir=top))
        else:
            suite.addTest(loader.loadTestsFromName(name))
    return suite


def main(names, load=load, make_checks=make_checks, set=set, print=print, write=os.write,
         exit_now=os._exit):
    """Every name the decision uses after repo code starts running is a local: a parameter bound
    when the runner is imported, or a value made before register() runs the hidden modules."""
    resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_LIMIT, FILE_LIMIT))
    out_fd = os.dup(1)  # the nonce's channel; model code that replaces sys.stdout does not touch it
    nonce = sys.stdin.readline().strip()
    sources = json.loads(sys.stdin.readline() or "{}")
    expected = json.loads(sys.stdin.readline() or "[]")
    if not nonce or not names:
        print("usage: eval_hidden_runner.py NAME [NAME ...] < input", file=sys.stderr)
        return 2
    top = os.path.abspath(os.getcwd())
    sys.path_hooks.insert(0, source_only_hook(top))  # before the repo is on sys.path
    sys.path_importer_cache.clear()
    loader = unittest.loader.TestLoader()
    # On the instance, so model code that sets them on the class cannot narrow which tests load.
    loader.testMethodPrefix, loader.testNamePatterns = "test", None
    stderr = sys.stderr
    runner = unittest.runner.TextTestRunner(stream=stderr, verbosity=1, resultclass=CountingResult)
    snapshot, changed = make_checks()
    before = snapshot(CHECKED_MODULES + (builtins,), [CountingResult])  # before any repo code runs
    sys.path.append(top)  # after the stdlib; discover finds it already there and leaves it
    hidden = register(sources)
    # The hidden classes too, so a test (or model code it calls) cannot rebind a later test.
    before.update(snapshot((), defined_in=hidden.values()))
    suite = load(loader, names, top, hidden)
    total = suite.countTestCases()
    result = runner.run(suite)
    patched = changed(before)
    if patched:
        print("hidden check refused: unittest changed during the run: %s" % ", ".join(patched),
              file=stderr)
        return 1
    if (0 < result.ran == result.successes == total and result.problems == 0 and result.skips == 0
            and expected and set(expected) <= result.passed_ids):
        stderr.flush()
        write(out_fd, (nonce + "\n").encode())
        exit_now(0)  # no exit handler the model registered runs after the nonce
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
