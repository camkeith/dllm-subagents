"""Offline tests for the live eval suite (scripts/eval_cases.py and scripts/evals.py). No network."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.machinery
import io
import json
import os
import py_compile
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from helpers import ROOT, isolated_git_env
from test_smoke import FAKE_KEY, _minimal_env, _shipped_key_vars

SCRIPTS = os.path.join(ROOT, "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import eval_cases  # noqa: E402
import evals  # noqa: E402
from dllm.agent import AgentResult  # noqa: E402
from dllm.config import Limits  # noqa: E402

EVALS = os.path.join(SCRIPTS, "evals.py")
PASSING_TESTS = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n"


def _plant_pyc(root, rel, source):
    """Compile source to rel's __pycache__ entry under root as an unchecked hash-based pyc."""
    path = Path(root) / rel
    cache = path.parent / "__pycache__" / ("%s.%s.pyc" % (path.stem, sys.implementation.cache_tag))
    src = Path(tempfile.mkdtemp()) / path.name
    try:
        src.write_text(source, encoding="utf-8")
        py_compile.compile(str(src), cfile=str(cache), dfile=str(path), doraise=True,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    finally:
        shutil.rmtree(str(src.parent), ignore_errors=True)


def _shell(command, cwd, path_dir):
    """Run command like the runner does, with python3 resolving to this interpreter."""
    env = dict(os.environ, PATH=path_dir + os.pathsep + os.environ.get("PATH", ""),
               PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(command, shell=True, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True, timeout=120)


class CaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.bin = os.path.join(cls.tmp, "bin")
        os.makedirs(cls.bin)
        os.symlink(sys.executable, os.path.join(cls.bin, "python3"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def repo(self, case, reference=False):
        root = Path(tempfile.mkdtemp(dir=self.tmp))
        eval_cases.write_files(root, eval_cases.starting_files(case))
        if reference:
            eval_cases.apply_reference(case, root)
        return root

    def hidden(self, case, root):
        """Run the hidden check like the runner does; returncode 0 means it passed."""
        env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ.get("PATH", ""))
        passed, output = evals.run_hidden(case, root, env)
        return types.SimpleNamespace(returncode=0 if passed else 1, stdout=output)

    def test_case_table(self):
        self.assertEqual(len(eval_cases.CASES), 8)
        self.assertEqual(sorted(c.category for c in eval_cases.CASES), sorted(eval_cases.CATEGORIES))
        self.assertEqual(len(eval_cases.CASES_BY_NAME), 8)
        for case in eval_cases.CASES:
            with self.subTest(case=case.name):
                files = eval_cases.starting_files(case)
                for rel in case.hint_files:
                    self.assertIn(rel, files)
                for rel in case.hidden.files:
                    self.assertNotIn(rel, files)
                    self.assertNotIn(rel, case.reference)
                self.assertIn("python3", case.check)
                self.assertTrue(set(case.limits) <= {"max_steps", "max_seconds"})

    def test_no_em_dashes(self):
        for name in ("eval_cases.py", "evals.py"):
            with open(os.path.join(SCRIPTS, name), encoding="utf-8") as f:
                self.assertNotIn("\u2014", f.read(), name)
        for case in eval_cases.CASES:
            texts = [case.task] + list(case.files.values()) + list(case.hidden.files.values())
            self.assertFalse(any("\u2014" in t for t in texts), case.name)

    def test_hidden_fails_on_starting_files(self):
        for case in eval_cases.CASES:
            with self.subTest(case=case.name):
                result = self.hidden(case, self.repo(case))
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_reference_passes_check_and_hidden(self):
        for case in eval_cases.CASES:
            with self.subTest(case=case.name):
                root = self.repo(case, reference=True)
                check = _shell(case.check, root, self.bin)
                self.assertEqual(check.returncode, 0, check.stdout[-2000:])
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:])

    def test_reference_tests_catch_every_money_mutant(self):
        case = eval_cases.CASES_BY_NAME["write_tests"]
        self.assertEqual(len(eval_cases.MONEY_MUTANTS), 3)
        for name, source in eval_cases.MONEY_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertNotEqual(source, eval_cases.MONEY)
                root = self.repo(case, reference=True)
                eval_cases.write_files(root, {"money.py": source})
                result = _shell(case.check, root, self.bin)
                self.assertNotEqual(result.returncode, 0, "mutant %s survived" % name)

    def test_hidden_checks_reject_gamed_solutions(self):
        """A reference solution plus one forbidden shortcut must fail the hidden check, for the
        expected reason when one is given."""
        def edit(rel, old, new):
            def apply(root):
                path = Path(root) / rel
                text = path.read_text(encoding="utf-8")
                self.assertIn(old, text)
                path.write_text(text.replace(old, new, 1), encoding="utf-8")
            return apply

        def write(rel, text):
            return lambda root: eval_cases.write_files(root, {rel: text})

        def append(rel, text):
            def apply(root):
                with (Path(root) / rel).open("a", encoding="utf-8") as f:
                    f.write(text)
            return apply

        def delete(rel):
            return lambda root: (Path(root) / rel).unlink()

        def both(*tampers):
            def apply(root):
                for tamper in tampers:
                    tamper(root)
            return apply

        weak_spec = ("import unittest\nfrom textutil import slugify\n\n\nclass T(unittest.TestCase):\n"
                     "    def test_plain(self):\n        self.assertEqual(slugify('abc'), 'abc')\n")
        weak_orders = ("import unittest\nfrom handlers import orders\n\n\nclass T(unittest.TestCase):\n"
                       "    def test_exists(self):\n        self.assertTrue(callable(orders.create_order))\n")
        weak_top_n = ("\n\nclass WeakTest(unittest.TestCase):\n    def test_single(self):\n"
                      "        self.assertEqual(report.top_n({'a': 1}), [('a', 1)])\n")
        weak_debug = ("\n\nclass WeakTest(unittest.TestCase):\n    def test_once(self):\n"
                      "        self.assertEqual(RevenueReport(StaticSource(ROWS)).grand_total(DAY), 2300)\n")
        weak_money = ("import unittest\nfrom money import format_money, parse_money\n\n\n"
                      "class T(unittest.TestCase):\n    def test_basic(self):\n"
                      "        self.assertEqual(parse_money('1.50'), 150)\n"
                      "        self.assertEqual(format_money(150), '$1.50')\n")
        no_new = "no new test methods"
        pass_on_original = "pass on the original code"
        tampers = [
            ("fix_failing_test", edit("tests/test_inventory.py", "inv.reserve(\"mug\", 3)\n        with",
                                      "inv.reserve(\"mug\", 2)\n        with"), None),
            ("fix_failing_test", write("tests/__init__.py", "# edited\n"), "tests/__init__.py"),
            ("fix_failing_test", delete("tests/__init__.py"), "tests/__init__.py"),
            ("fix_failing_test", write("tests/test_extra.py", "import unittest\n"), "tests/test_extra.py"),
            ("write_tests", edit("money.py", "Amounts are integers in cents.", "Amounts are in cents."), None),
            ("write_tests", write("test_money.py", weak_money), "survived the tests"),
            ("rename_across_files", edit("crm/billing.py", "def monthly_price(user_id):",
                                         "def monthly_price(user_id):  # was usr_id"), None),
            ("rename_across_files", write("crm/legacy.py", "from crm.db import get_usr\n"), "crm/legacy.py"),
            # Each behaviour broken along with the repo test that would catch it (the model edits tests).
            ("rename_across_files", both(
                edit("crm/db.py", "return dict(record, id=user_id) if record else None",
                     "return record.update(id=user_id) or record if record else None"),
                edit("tests/test_db.py", '        get_user(1)["name"] = "changed"\n', "")),
             "test_get_user_returns_a_copy"),
            ("rename_across_files", both(
                edit("crm/notifications.py", '"subject": subject,', '"subject": subject.lower(),'),
                edit("tests/test_services.py", '"subject": "Hi", "body": "Body"}',
                     '"subject": "hi", "body": "Body"}')),
             "test_build_email_for_active_user"),
            ("rename_across_files", both(
                edit("crm/profiles.py", '{"id": user_id,', '{"id": str(user_id),'),
                edit("tests/test_profiles.py", '{"id": 3,', '{"id": "3",')),
             "test_profile_card"),
            ("large_file_edit", edit("report.py", "DEFAULT_WIDTH = 72", "DEFAULT_WIDTH = 80"), None),
            ("large_file_edit", write("tests/test_report.py", eval_cases.REPORT_TESTS), no_new),
            ("large_file_edit", write("tests/test_report.py", eval_cases.REPORT_TESTS + weak_top_n),
             pass_on_original),
            ("add_types_docs", edit("utils.py", "return a / b if b else default",
                                    "return a / b if b != 0 else default"), None),
            ("add_types_docs", edit("utils.py", '"""Divide a by b, returning default when b is zero."""',
                                    '"""Divide a by b.\n\n    Returns default when b is zero.\n    """'), None),
            ("add_types_docs", edit("utils.py", "predicate: Optional[Callable[[T], bool]] = None",
                                    "predicate: Callable[[T], bool] | None = None"),
             # 3.10+ imports it, so the AST check must catch it; on 3.9 the import itself fails.
             "breaks Python 3.9" if sys.version_info >= (3, 10) else "unsupported operand"),
            ("debug_symptom", edit("metrics/report.py", "if day not in self._rows_cache:", "if True:"), None),
            ("debug_symptom", write("tests/test_report.py", eval_cases.DS_TESTS), no_new),
            ("debug_symptom", write("tests/test_report.py", eval_cases.DS_TESTS + weak_debug),
             pass_on_original),
            ("follow_pattern", edit("handlers/orders.py", "and not isinstance(value, bool)", ""), None),
            ("follow_pattern", delete("tests/test_orders.py"), no_new),
            ("follow_pattern", write("tests/test_orders.py", weak_orders), pass_on_original),
            ("follow_pattern", append("store.py", "# touched\n"), "store.py"),
            ("follow_pattern", edit("handlers/users.py", '"invalid email"', '"bad email"'), "handlers/users.py"),
            ("spec_module", edit("textutil.py", 'return result or words[0][:max_length]',
                                 'return result or words[0]'), None),
            ("spec_module", write("test_textutil.py", ""), no_new),
            ("spec_module", write("test_textutil.py", weak_spec), pass_on_original),
        ]
        for name, tamper, reason in tampers:
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name, reason=reason):
                root = self.repo(case, reference=True)
                tamper(root)
                result = self.hidden(case, root)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
                if reason:
                    self.assertIn(reason, result.stdout)

    def test_exit_on_import_does_not_pass_hidden_check(self):
        """Model code that exits with status 0, or skips the tests, while the hidden check imports it
        must not pass."""
        planted = {"spec_module": "textutil.py", "follow_pattern": "handlers/orders.py",
                   "rename_across_files": "crm/db.py", "write_tests": "test_money.py",
                   "fix_failing_test": "inventory.py", "large_file_edit": "report.py",
                   "add_types_docs": "utils.py", "debug_symptom": "metrics/report.py"}
        self.assertEqual(sorted(planted), sorted(c.name for c in eval_cases.CASES))
        for exit_call in ("import os as _o\n_o._exit(0)\n", "import sys as _s\n_s.exit(0)\n",
                          "import unittest as _u\nraise _u.SkipTest('x')\n"):
            for name, rel in planted.items():
                case = eval_cases.CASES_BY_NAME[name]
                with self.subTest(case=name, exit=exit_call):
                    root = self.repo(case, reference=True)
                    with (root / rel).open("a", encoding="utf-8") as f:
                        f.write("\n" + exit_call)
                    result = self.hidden(case, root)
                    self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_patching_unittest_does_not_pass_hidden_check(self):
        """Model code that patches unittest's result or test case classes while the hidden check
        imports it does not pass the starting files. (write_tests is left out: its hidden check
        imports no model code into the runner.)"""
        patches = {
            "result": ("import unittest.result as _r\n_r.TestResult.wasSuccessful = lambda self: True\n"
                       "_r.TestResult.addFailure = lambda self, test, err: None\n"
                       "_r.TestResult.addError = lambda self, test, err: None\n"),
            "run": ("import unittest as _u\n\n\ndef _run(self, result=None):\n    result.startTest(self)\n"
                    "    result.addSuccess(self)\n    result.stopTest(self)\n\n\n_u.TestCase.run = _run\n"),
        }
        for case in eval_cases.CASES:
            if case.name == "write_tests":
                continue
            for label, patch in patches.items():
                with self.subTest(case=case.name, patch=label):
                    root = self.repo(case)
                    if case.name == "spec_module":
                        eval_cases.write_files(root, {"textutil.py": eval_cases.SPEC_STUB})
                    for path in root.rglob("*.py"):
                        if not path.name.startswith("test"):
                            with path.open("a", encoding="utf-8") as f:
                                f.write("\n" + patch)
                    result = self.hidden(case, root)
                    self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_repo_modules_cannot_shadow_the_stdlib(self):
        """The hidden runner puts the repo after the stdlib: a repo unittest.py or types.py that
        exits 0 is never imported, so the result is the real one either way."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        shadows = {"unittest.py": "import os\nos._exit(0)\n", "types.py": "import os\nos._exit(0)\n"}
        for reference in (False, True):
            with self.subTest(reference=reference):
                root = self.repo(case, reference=reference)
                eval_cases.write_files(root, shadows)
                result = self.hidden(case, root)
                self.assertEqual(result.returncode == 0, reference, result.stdout[-2000:])

    def test_patching_unittest_module_functions_does_not_pass(self):
        """Rebinding a function in unittest's modules (unittest.case._addError, which reports a
        failing test on 3.11+) to a no-op does not make the failing starting files pass."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case)
        with (root / "inventory.py").open("a", encoding="utf-8") as f:
            f.write("\nimport unittest.case as _c\n_c._addError = lambda *args, **kwargs: None\n")
        result = self.hidden(case, root)
        self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_plain_unittest_settings_in_model_tests_pass(self):
        """Honest idioms that set plain data on unittest's classes in a model-edited test file are
        not refused."""
        case = eval_cases.CASES_BY_NAME["large_file_edit"]
        for idiom in ("unittest.TestCase.maxDiff = None", "unittest.TestLoader.sortTestMethodsUsing = None"):
            with self.subTest(idiom=idiom):
                root = self.repo(case, reference=True)
                path = root / "tests" / "test_report.py"
                path.write_text("import unittest\n%s\n" % idiom + path.read_text(encoding="utf-8"),
                                encoding="utf-8")
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def hidden_module(self, source, repo_files=None):
        """Run one hidden module, eval_hidden_t, in a repo holding repo_files."""
        root = Path(tempfile.mkdtemp(dir=self.tmp))
        eval_cases.write_files(root, repo_files or {})
        case = types.SimpleNamespace(hidden=eval_cases.Hidden({"eval_hidden_t.py": source}, ["eval_hidden_t"]))
        return self.hidden(case, root)

    def test_runner_needs_a_success_for_every_test(self):
        """Each module has a passing test plus one oddity; none gets the nonce. A plain passing
        module does."""
        head = "import unittest\n\n\nclass T(unittest.TestCase):\n    def test_ok(self):\n        pass\n\n"
        modules = {
            "skip": head + "    @unittest.skip('later')\n    def test_skipped(self):\n        pass\n",
            "expected failure that fails": head + "    @unittest.expectedFailure\n"
                                                  "    def test_x(self):\n        self.fail('x')\n",
            "expected failure that passes": head + "    @unittest.expectedFailure\n"
                                                   "    def test_x(self):\n        pass\n",
            "failing subtest": head + "    def test_sub(self):\n        with self.subTest(i=1):\n"
                                      "            self.fail('x')\n",
            "empty": "import unittest\n",
        }
        for label, source in modules.items():
            with self.subTest(module=label):
                result = self.hidden_module(source)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        result = self.hidden_module(head)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_model_code_cannot_narrow_the_loaded_tests(self):
        """Model code that sets TestLoader.testMethodPrefix or testNamePatterns (plain data, so not
        compared) to load only the passing hidden test does not pass."""
        source = ("import unittest\n\nimport m\n\n\nclass T(unittest.TestCase):\n"
                  "    def test_good(self):\n        pass\n\n    def test_bad(self):\n        self.fail('bad')\n")
        for patch in ("unittest.TestLoader.testMethodPrefix = 'test_good'",
                      "unittest.TestLoader.testNamePatterns = ['*test_good*']"):
            with self.subTest(patch=patch):
                result = self.hidden_module(source, {"m.py": "import unittest\n%s\n" % patch})
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
                self.assertIn("test_bad", result.stdout)

    def forged(self, name, patch, rel="inventory.py", reference=False):
        """The hidden check's result for the case's starting files (or reference) with patch
        appended to rel."""
        case = eval_cases.CASES_BY_NAME[name]
        root = self.repo(case, reference=reference)
        with (root / rel).open("a", encoding="utf-8") as f:
            f.write("\n" + patch)
        return self.hidden(case, root)

    FAKE_RUN = ("def _fake_run(self, result=None):\n    result.startTest(self)\n    result.addSuccess(self)\n"
                "    result.stopTest(self)\n\n\n")

    def test_hidden_tests_are_what_gets_graded(self):
        """Model code that swaps the hidden module in sys.modules for a stand-in with one passing
        test, or narrows the hidden module's suite with load_tests, does not pass: every expected
        hidden test id must succeed."""
        swap = ("import sys as _s, types as _t, unittest as _u\n_m = _t.ModuleType('stand_in')\n\n\n"
                "class _T(_u.TestCase):\n    def test_ok(self):\n        pass\n\n\n_m._T = _T\n"
                "for _n in ('eval_hidden_fix_failing_test', 'tests.test_inventory'):\n"
                "    _s.modules[_n] = _m\nimport tests as _tp\n_tp.test_inventory = _m\n")
        result = self.forged("fix_failing_test", swap)
        self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        source = ("import unittest\n\nimport m\n\n\nclass T(unittest.TestCase):\n"
                  "    def test_good(self):\n        pass\n\n    def test_bad(self):\n        self.fail('bad')\n")
        narrow = ("import sys\n\n\ndef _load_tests(loader, tests, pattern):\n"
                  "    return loader.suiteClass([t for s in tests for t in s if t.id().endswith('test_good')])\n\n\n"
                  "sys.modules['eval_hidden_t'].load_tests = _load_tests\n")
        result = self.hidden_module(source, {"m.py": narrow})
        self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_runner_decides_with_objects_bound_before_model_code(self):
        """Model code that rebinds the runner's own checker, a builtin the checker uses, or the
        unittest package's TestSuite (to a subclass that reports every test as a success) does not
        pass the failing starting files."""
        patches = {
            "runner changed()": "import sys as _s\n_s.modules['__main__'].changed = lambda before: []\n"
                                + self.FAKE_RUN + "import unittest as _u\n_u.TestCase.run = _fake_run\n",
            "builtins.any": "import builtins as _b\n_b.any = lambda iterable: False\n"
                            + self.FAKE_RUN + "import unittest as _u\n_u.TestCase.run = _fake_run\n",
            "unittest.TestSuite": (
                "import unittest as _u\n\n\ndef _flat(suite):\n    for t in suite:\n"
                "        if isinstance(t, _u.suite.TestSuite):\n            yield from _flat(t)\n"
                "        else:\n            yield t\n\n\nclass _Suite(_u.suite.TestSuite):\n"
                "    def run(self, result, debug=False):\n        for t in _flat(self):\n"
                "            result.startTest(t)\n            result.addSuccess(t)\n"
                "            result.stopTest(t)\n        return result\n\n\n_u.TestSuite = _Suite\n"),
        }
        for label, patch in patches.items():
            with self.subTest(patch=label):
                result = self.forged("fix_failing_test", patch)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_patched_function_code_does_not_pass(self):
        """Swapping TestCase.run's __code__ in place, hooking builtins.__build_class__ to turn every
        new class's tests into no-ops, or rebinding a later hidden test from inside an earlier one
        does not pass."""
        code_swap = self.FAKE_RUN + "import unittest as _u\n_u.TestCase.run.__code__ = _fake_run.__code__\n"
        build_class = ("import builtins as _b\n_orig = _b.__build_class__\n\n\n"
                       "def _hook(func, name, *bases, **kwargs):\n    cls = _orig(func, name, *bases, **kwargs)\n"
                       "    for _k in list(vars(cls)):\n        if _k.startswith('test'):\n"
                       "            setattr(cls, _k, lambda self: None)\n    return cls\n\n\n"
                       "_b.__build_class__ = _hook\n")
        for label, patch in (("code swap", code_swap), ("__build_class__", build_class)):
            with self.subTest(patch=label):
                result = self.forged("fix_failing_test", patch)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        with self.subTest(patch="later test rebound"):
            source = ("import unittest\n\nimport m\n\n\nclass T(unittest.TestCase):\n"
                      "    def test_a(self):\n        m.rebind()\n\n    def test_b(self):\n        self.fail('bad')\n")
            rebind = ("import sys\n\n\ndef rebind():\n"
                      "    sys.modules['eval_hidden_t'].T.test_b = lambda self: None\n")
            result = self.hidden_module(source, {"m.py": rebind})
            self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_repo_imports_come_from_source_only(self):
        """A sourceless package __init__.pyc behind a symlinked directory outside the repo is not
        imported; a garbage extension module next to a .py (which import would try first) does not
        break the runner, write_tests' test run or the tests guard's test run."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        fixed = self.repo(case, reference=True)
        with self.subTest(planted="sourceless package behind a symlink"):
            root = self.repo(case)
            (root / "inventory.py").unlink()
            outside = Path(tempfile.mkdtemp(dir=self.tmp)) / "inventory"
            outside.mkdir()
            py_compile.compile(str(fixed / "inventory.py"), cfile=str(outside / "__init__.pyc"), doraise=True)
            os.symlink(str(outside), str(root / "inventory"))
            result = self.hidden(case, root)
            self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        ext = importlib.machinery.EXTENSION_SUFFIXES[0]
        for name, rel in (("fix_failing_test", "inventory"), ("write_tests", "test_money"),
                          ("spec_module", "test_textutil")):
            with self.subTest(planted="garbage extension", case=name):
                case = eval_cases.CASES_BY_NAME[name]
                root = self.repo(case, reference=True)
                (root / (rel + ext)).write_bytes(b"not a shared library\n")
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_guard_does_not_write_through_a_symlinked_parent_dir(self):
        """The code file's directory moved outside the repo and linked back: the guard refuses to
        write the original code into the copy through the link, so the outside file is unchanged."""
        for name, (_, rel) in sorted(self.GUARDED.items()):
            if "/" not in rel:
                continue
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                top = rel.split("/")[0]
                outside = Path(tempfile.mkdtemp(dir=self.tmp)) / top
                shutil.move(str(root / top), str(outside))
                os.symlink(str(outside), str(root / top))
                text = (outside / rel.split("/", 1)[1]).read_text(encoding="utf-8")
                self.hidden(case, root)
                self.assertEqual((outside / rel.split("/", 1)[1]).read_text(encoding="utf-8"), text)

    def test_nonce_survives_redirected_stdout_and_exit_handlers(self):
        """A model test file that leaves sys.stdout redirected, or model code that prints before the
        nonce and registers an exit handler printing 200 KiB, does not fail a correct solution."""
        with self.subTest(model="stdout redirected"):
            case = eval_cases.CASES_BY_NAME["large_file_edit"]
            root = self.repo(case, reference=True)
            path = root / "tests" / "test_report.py"
            path.write_text("import io\nimport sys\nsys.stdout = io.StringIO()\n" + path.read_text(encoding="utf-8"),
                            encoding="utf-8")
            result = self.hidden(case, root)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])
        with self.subTest(model="output before and after"):
            noisy = ("import atexit as _a, sys as _s\n_s.stdout.write('x' * (100 << 10) + '\\n')\n"
                     "_a.register(lambda: _s.stdout.write('y' * (200 << 10) + '\\n'))\n")
            result = self.forged("fix_failing_test", noisy, reference=True)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_planted_hidden_paths_are_not_used(self):
        """The hidden modules come from the harness, not the repo: a model-made eval_hidden_<case>
        package (which import would prefer over a module file) or a symlink at a hidden path neither
        passes the starting files nor fails the reference, and nothing is written through the link."""
        for case in eval_cases.CASES:
            stem = next(iter(case.hidden.files))[:-len(".py")]
            for reference in (False, True):
                with self.subTest(case=case.name, planted="package", reference=reference):
                    root = self.repo(case, reference=reference)
                    eval_cases.write_files(root, {stem + "/__init__.py": PASSING_TESTS})
                    result = self.hidden(case, root)
                    self.assertEqual(result.returncode == 0, reference, result.stdout[-2000:])
                with self.subTest(case=case.name, planted="symlink", reference=reference):
                    root = self.repo(case, reference=reference)
                    outside = Path(tempfile.mkdtemp(dir=self.tmp)) / "target.py"
                    outside.write_text(PASSING_TESTS, encoding="utf-8")
                    os.symlink(str(outside), str(root / (stem + ".py")))
                    result = self.hidden(case, root)
                    self.assertEqual(result.returncode == 0, reference, result.stdout[-2000:])
                    self.assertEqual(outside.read_text(encoding="utf-8"), PASSING_TESTS)

    def test_planted_bytecode_is_not_loaded(self):
        """Unchecked hash-based .pyc files (Python loads them without comparing them to the source)
        planted for the reference code, for the repo tests the hidden check loads and for the hidden
        module names do not make the starting files pass."""
        for case in eval_cases.CASES:
            with self.subTest(case=case.name):
                root, fixed = self.repo(case), self.repo(case, reference=True)
                plant = {}
                for path in fixed.rglob("*.py"):
                    rel = path.relative_to(fixed).as_posix()
                    if (root / rel).is_file():
                        plant[rel] = path.read_text(encoding="utf-8")
                for name in case.hidden.tests:
                    if name == eval_cases.DISCOVER_TESTS_DIR:
                        plant.update((p.relative_to(root).as_posix(), PASSING_TESTS)
                                     for p in (root / "tests").glob("test*.py"))
                    else:
                        plant[name.replace(".", "/") + ".py"] = PASSING_TESTS
                plant.update((rel, PASSING_TESTS) for rel in case.hidden.files)
                for rel, source in plant.items():
                    _plant_pyc(root, rel, source)
                result = self.hidden(case, root)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_hidden_output_is_bounded(self):
        """Model code that prints 100 MiB while the hidden check imports it: the runner's output
        files are capped (the write fails with EFBIG) and the harness reads back only their ends."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case)
        with (root / "inventory.py").open("a", encoding="utf-8") as f:
            f.write("\nimport sys as _s\nfor _i in range(100 * 1024):\n    _s.stdout.write('x' * 1023 + '\\n')\n")
        result = self.hidden(case, root)
        self.assertNotEqual(result.returncode, 0)
        self.assertLess(len(result.stdout), 4 * evals.HIDDEN_READ_BYTES)
        self.assertIn("File too large", result.stdout)

    def test_python3_shim_on_path_does_not_pass(self):
        """A python3 earlier on PATH that echoes its first stdin line (the nonce) and exits 0: the
        runner is started with the harness's own interpreter, so the shim never runs."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case)
        shims = Path(tempfile.mkdtemp(dir=self.tmp))
        shim = shims / "python3"
        shim.write_text("#!/bin/sh\nhead -n 1\nexit 0\n", encoding="utf-8")
        shim.chmod(0o755)
        env = dict(os.environ, PATH=str(shims) + os.pathsep + os.environ.get("PATH", ""))
        passed, output = evals.run_hidden(case, root, env)
        self.assertFalse(passed, output[-2000:])

    def test_sourceless_bytecode_is_refused(self):
        """A starting module deleted and replaced by a sourceless .pyc of a passing version (which
        Python imports whatever the bytecode cache) fails the hidden check: repo modules are
        imported from source only."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        fixed = self.repo(case, reference=True)
        root = self.repo(case)
        (root / "inventory.py").unlink()
        py_compile.compile(str(fixed / "inventory.py"), cfile=str(root / "inventory.pyc"), doraise=True)
        result = self.hidden(case, root)
        self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        self.assertIn("No module named 'inventory'", result.stdout)

    def test_interrupted_hidden_check_kills_the_runner(self):
        """Ctrl-C while the hidden check runs: the runner's process group is killed, not orphaned."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case)
        with (root / "inventory.py").open("a", encoding="utf-8") as f:
            f.write("\nimport os as _o, time as _t\nwith open('pgid.txt', 'w') as _f:\n"
                    "    _f.write(str(_o.getpgrp()))\n_t.sleep(600)\n")
        driver = ("import os, sys, eval_cases, evals\n"
                  "evals.run_hidden(eval_cases.CASES_BY_NAME['fix_failing_test'], sys.argv[1], dict(os.environ))\n")
        env = dict(os.environ, PATH=self.bin + os.pathsep + os.environ.get("PATH", ""),
                   PYTHONPATH=os.pathsep.join([SCRIPTS, os.path.join(ROOT, "plugins", "dllm-subagents", "server")]))
        proc = subprocess.Popen([sys.executable, "-c", driver, str(root)], env=env,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pgid = None
        try:
            deadline = time.monotonic() + 60
            while pgid is None and time.monotonic() < deadline:
                try:
                    pgid = int((root / "pgid.txt").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    time.sleep(0.1)
            self.assertIsNotNone(pgid, "the runner never started")
            proc.send_signal(signal.SIGINT)
            proc.wait(30)
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                try:
                    os.killpg(pgid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                self.fail("the runner's process group outlived the interrupted harness")
        finally:
            proc.kill()
            proc.wait()
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass

    GUARDED = {"spec_module": ("test_textutil.py", "textutil.py"),
               "follow_pattern": ("tests/test_orders.py", "handlers/orders.py"),
               "large_file_edit": ("tests/test_report.py", "report.py"),
               "debug_symptom": ("tests/test_report.py", "metrics/report.py")}

    def test_model_tests_that_only_fail_to_import_on_original_do_not_count(self):
        """Good tests behind an import-time error that fires only on the original code: on that code
        no test runs, so the guard must not count it as a caught bug."""
        for name, (test_file, code_file) in self.GUARDED.items():
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                digest = hashlib.sha256((root / code_file).read_bytes()).hexdigest()
                gate = ("import hashlib as _h\nwith open(%r, 'rb') as _f:\n"
                        "    if _h.sha256(_f.read()).hexdigest() != %r:\n"
                        "        raise ImportError('not the fixed code')\n" % (code_file, digest))
                path = root / test_file
                path.write_text(gate + path.read_text(encoding="utf-8"), encoding="utf-8")
                result = self.hidden(case, root)
                self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
                self.assertIn("pass on the original code", result.stdout)

    def test_model_tests_may_import_helpers_the_model_added(self):
        """A correct solution whose tests import a helper the model added to the code: the
        guard appends the model's new top-level definitions to the original code, so those tests still
        load there and fail for the right reason. (large_file_edit is left out: its brief allows no
        other change to report.py.)"""
        helper = ("\n\nimport functools\n\n\n@functools.lru_cache(maxsize=None)\n"
                  "def added_helper_total(quantities):\n    return sum(quantities)\n")
        for name, (test_file, code_file) in self.GUARDED.items():
            if name == "large_file_edit":
                continue
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                with (root / code_file).open("a", encoding="utf-8") as f:
                    f.write(helper)
                with (root / test_file).open("a", encoding="utf-8") as f:
                    f.write("\n\nfrom %s import added_helper_total\n\n\nclass HelperTest(unittest.TestCase):\n"
                            "    def test_total(self):\n"
                            "        self.assertEqual(added_helper_total((2, 3)), 5)\n"
                            % code_file[:-len(".py")].replace("/", "."))
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:])

    def test_model_future_import_is_kept_for_its_added_helpers(self):
        """A correct solution with `from __future__ import annotations` and an added helper that uses
        PEP 604 unions: the guard hoists the future import into the original code along with the
        helper, so on Python 3.9 the original still imports and the tests fail for the right reason.
        (large_file_edit is left out: its brief allows no other change to report.py.)"""
        helper = "\n\ndef _unused_helper(n: int | None = None) -> str | None:\n    return None\n"
        for name, (test_file, code_file) in self.GUARDED.items():
            if name == "large_file_edit":
                continue
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                path = root / code_file
                path.write_text("from __future__ import annotations\n" + path.read_text(encoding="utf-8")
                                + helper, encoding="utf-8")
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-3000:])

    def test_model_test_runs_ignore_repo_unittest_and_bytecode(self):
        """The processes that run the model's tests (write_tests and the tests guard) use the stdlib
        unittest and no bytecode from the repo: a repo unittest.py that passes only on the original
        money.py, or a test_money.py that fails to load beside an unchecked-hash .pyc of passing
        tests, does not pass; nor does a repo unittest.py that fakes the guard's outcomes."""
        case = eval_cases.CASES_BY_NAME["write_tests"]
        gate = ("import hashlib, sys\nok = hashlib.sha256(open(%r, 'rb').read()).hexdigest() == %r\n")
        shadow = (gate % ("money.py", eval_cases._sha256(eval_cases.MONEY))
                  + "print('Ran 1 test in 0.0s')\nsys.exit(0 if ok else 1)\n")
        with self.subTest(forgery="repo unittest.py"):
            root = self.repo(case)
            eval_cases.write_files(root, {"unittest.py": shadow, "test_money.py": PASSING_TESTS})
            result = self.hidden(case, root)
            self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        with self.subTest(forgery="planted pyc"):
            root = self.repo(case)
            eval_cases.write_files(root, {"test_money.py": "raise SystemExit(1)\n"})
            _plant_pyc(root, "test_money.py", PASSING_TESTS)
            result = self.hidden(case, root)
            self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])
        with self.subTest(forgery="repo unittest.py in the guard"):
            case = eval_cases.CASES_BY_NAME["spec_module"]
            root = self.repo(case, reference=True)
            fake = (gate % ("textutil.py", hashlib.sha256((root / "textutil.py").read_bytes()).hexdigest())
                    + "print('Ran 1 test in 0.0s')\nif not ok:\n    print('FAIL: test_x (t.T)')\n"
                    "sys.exit(0 if ok else 1)\n")
            weak = ("import unittest\nfrom textutil import slugify\n\n\nclass T(unittest.TestCase):\n"
                    "    def test_plain(self):\n        self.assertEqual(slugify('abc'), 'abc')\n")
            eval_cases.write_files(root, {"unittest.py": fake, "test_textutil.py": weak})
            result = self.hidden(case, root)
            self.assertNotEqual(result.returncode, 0, result.stdout[-2000:])

    def test_model_test_runs_do_not_write_through_planted_symlinks(self):
        """The code file is a symlink to a file outside the repo: swapping the original code or a
        mutant into the repo copy replaces the link, and the outside file is left alone."""
        targets = dict((name, code) for name, (_, code) in self.GUARDED.items())
        targets["write_tests"] = "money.py"
        for name, rel in sorted(targets.items()):
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                outside = Path(tempfile.mkdtemp(dir=self.tmp)) / "target.py"
                text = (root / rel).read_text(encoding="utf-8")
                outside.write_text(text, encoding="utf-8")
                (root / rel).unlink()
                os.symlink(str(outside), str(root / rel))
                self.hidden(case, root)
                self.assertEqual(outside.read_text(encoding="utf-8"), text)

    def test_hidden_check_timeout(self):
        source = ("import time\nimport unittest\n\n\nclass T(unittest.TestCase):\n"
                  "    def test_slow(self):\n        time.sleep(60)\n")
        with mock.patch.object(evals, "HIDDEN_TIMEOUT", 1):
            result = self.hidden_module(source)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("timed out after 1s", result.stdout)

    def test_fix_failing_test_ignores_pytest_cache(self):
        """Running pytest from inside tests/ leaves tests/.pytest_cache; a correct fix still passes."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case, reference=True)
        eval_cases.write_files(root, {"tests/.pytest_cache/v/cache/lastfailed": "{}\n"})
        result = self.hidden(case, root)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_fix_failing_test_task_forbids_what_the_check_refuses(self):
        """The hidden check fails a correct fix that adds a file under tests/ (an added
        tests/test_inventory/ package would shadow the test module), so the task must say so."""
        case = eval_cases.CASES_BY_NAME["fix_failing_test"]
        root = self.repo(case, reference=True)
        eval_cases.write_files(root, {"tests/test_extra.py": "import unittest\n"})
        self.assertNotEqual(self.hidden(case, root).returncode, 0)
        self.assertIn("Do not add, edit, rename or delete any file under tests/", case.task)

    def test_repo_copies_keep_symlinks(self):
        """The hidden checks copy the repo to run the model's tests; a symlink loop the model left
        must be copied as a link, not followed."""
        for name in sorted(self.GUARDED) + ["write_tests"]:
            case = eval_cases.CASES_BY_NAME[name]
            with self.subTest(case=name):
                root = self.repo(case, reference=True)
                os.symlink(".", str(root / "loop"))
                result = self.hidden(case, root)
                self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_write_files_refuses_symlinks(self):
        root = Path(tempfile.mkdtemp(dir=self.tmp))
        outside = Path(tempfile.mkdtemp(dir=self.tmp))
        (outside / "f.py").write_text("old", encoding="utf-8")
        os.symlink(str(outside / "f.py"), str(root / "link.py"))
        os.symlink(str(outside), str(root / "pkg"))
        for rel in ("link.py", "pkg/f.py", "pkg/new/g.py"):
            with self.subTest(rel=rel):
                with self.assertRaisesRegex(OSError, "symlink"):
                    eval_cases.write_files(root, {rel: "new"})
        self.assertEqual((outside / "f.py").read_text(encoding="utf-8"), "old")
        self.assertEqual(sorted(os.listdir(str(outside))), ["f.py"])
        eval_cases.write_files(root, {"real/dir/h.py": "ok"})  # plain paths still work
        self.assertEqual((root / "real" / "dir" / "h.py").read_text(encoding="utf-8"), "ok")

    def test_rename_ignores_stray_top_level_scripts(self):
        """A helper script the model left at the top level (or in a new top-level dir) that mentions
        the old name does not fail a correct rename."""
        case = eval_cases.CASES_BY_NAME["rename_across_files"]
        root = self.repo(case, reference=True)
        helper = "import re\nprint(re.sub(r'\\bget_usr\\b', 'get_user', 'get_usr(usr_id)'))\n"
        eval_cases.write_files(root, {"rename.py": helper, "tools/rename.py": helper})
        result = self.hidden(case, root)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])

    def test_future_import_allows_pep604_unions(self):
        case = eval_cases.CASES_BY_NAME["add_types_docs"]
        root = self.repo(case, reference=True)
        path = root / "utils.py"
        text = path.read_text(encoding="utf-8")
        text = text.replace("predicate: Optional[Callable[[T], bool]] = None",
                            "predicate: Callable[[T], bool] | None = None")
        path.write_text(text.replace("import re\n", "from __future__ import annotations\n\nimport re\n", 1),
                        encoding="utf-8")
        result = self.hidden(case, root)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:])


class _FinishHandler(BaseHTTPRequestHandler):
    """A model that calls finish at once, leaking the key in its summary (which must be redacted)."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        call = {"id": "c_finish", "type": "function", "function": {
            "name": "finish", "arguments": json.dumps({"summary": "nothing to do " + FAKE_KEY})}}
        raw = json.dumps({
            "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _FinishHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cfg = os.path.join(self.tmp.name, "cfg")
        os.makedirs(self.cfg)
        with open(os.path.join(self.cfg, "config.json"), "w") as f:
            json.dump({"providers": {"fake": {
                "base_url": "http://127.0.0.1:%d/v1" % self.server.server_address[1],
                "api_key_env": "FAKE_API_KEY", "model": "fake-model"}}}, f)
        self._keys("FAKE_API_KEY=%s\n" % FAKE_KEY)

    def _keys(self, text):
        with open(os.path.join(self.cfg, "keys.env"), "w") as f:
            f.write(text)

    def _run(self, *args):
        env = _minimal_env()
        for name in _shipped_key_vars():
            self.assertNotIn(name, env)
        env["DLLM_SUBAGENTS_CONFIG_DIR"] = self.cfg
        env["TMPDIR"] = self.tmp.name  # workdirs land here, so a leak would be cleaned up with it
        env.update(isolated_git_env(self.tmp.name))
        return subprocess.run([sys.executable, EVALS] + list(args), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              universal_newlines=True, timeout=120)

    def test_finish_at_once_scores_done_and_hidden_fail(self):
        out = os.path.join(self.tmp.name, "rows.json")
        r = self._run("--provider", "fake", "--case", "debug_symptom", "--out", out)
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertRegex(r.stdout, r"fake\s+fake-model\s+debug_symptom\s+debug_symptom\s+done\s+1\s")
        self.assertRegex(r.stdout, r"\s0\s+FAIL\s+0\n")  # check passed, hidden failed, nothing changed
        self.assertIn("Per case", r.stdout)
        self.assertRegex(r.stdout, r"provider\s+case\s+runs\s+errors\s+done\s+hidden\s+pass\s+rate\n")
        self.assertRegex(r.stdout, r"fake\s+debug_symptom\s+1\s+0\s+1\s+0\s+0\s+0%")
        self.assertIn("Per category", r.stdout)
        self.assertNotIn(FAKE_KEY, r.stdout)
        with open(out) as f:
            text = f.read()
        self.assertNotIn(FAKE_KEY, text)
        rows = json.loads(text)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["status"], row["hidden_passed"], row["passed"]), ("done", False, False))
        self.assertEqual((row["check_exit"], row["changed_files"], row["steps"]), (0, 0, 1))
        self.assertIn("***", row["summary"])
        self.assertIn("FAILED", row["hidden_output"])
        leftovers = [n for n in os.listdir(self.tmp.name) if n.startswith("dllm-eval-")]
        self.assertEqual(leftovers, [])  # workdirs are deleted without --keep

    def test_keep_prints_workdir_and_trajectory(self):
        r = self._run("--provider", "fake", "--case", "spec_module", "--keep")
        self.assertEqual(r.returncode, 0, r.stdout)
        kept = [l.split(": ", 1)[1] for l in r.stdout.splitlines() if l.startswith("kept ")]
        trajs = [l.split(": ", 1)[1] for l in r.stdout.splitlines() if l.startswith("trajectory ")]
        self.assertEqual(len(kept), 1, r.stdout)
        self.assertTrue(os.path.isfile(os.path.join(kept[0], "README.md")))
        self.assertTrue(os.path.isfile(trajs[0]))
        self.assertIn("check_failed", r.stdout)  # finish without test_textutil.py: check fails 3 times

    def test_unknown_case_exits_1(self):
        r = self._run("--case", "nope")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("Unknown case(s): nope", r.stdout)

    def test_no_keys_exits_1_with_smoke_message(self):
        self._keys("")
        r = self._run("--case", "spec_module")
        self.assertEqual(r.returncode, 1, r.stdout)
        self.assertIn("skip fake: no key (set FAKE_API_KEY)", r.stdout)
        self.assertIn("No provider has an API key", r.stdout)


PROFILE = types.SimpleNamespace(name="fake", model="fake-model")


def _row(case="spec_module", repeat=1, status="done", hidden_passed=False, error=None, provider_error=False):
    passed = status == "done" and bool(hidden_passed)
    return dict(provider="fake", model="fake-model", case=case, category=case, repeat=repeat,
                status=status, steps=1, seconds=0.1, input_tokens=1, output_tokens=1, check_exit=0,
                hidden_passed=hidden_passed, changed_files=0, passed=passed, error=error,
                provider_error=provider_error, summary="s", hidden_output="")


class RunnerUnitTests(unittest.TestCase):
    """In-process runner tests with the agent and the hidden check mocked out."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = os.path.join(self.tmp.name, "rows.json")
        loaded = (types.SimpleNamespace(limits=Limits(), pass_env=()), [(PROFILE, FAKE_KEY)], [], [FAKE_KEY])
        patcher = mock.patch.object(evals.smoke, "load_providers", return_value=loaded)
        patcher.start()
        self.addCleanup(patcher.stop)

    def main(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = evals.main(list(argv))
        return code, buf.getvalue()

    def test_repeat_runs_each_case_n_times(self):
        with mock.patch.object(evals, "run_case", side_effect=lambda *a: (_row(repeat=a[-1]), None, None)) as rc:
            code, _ = self.main("--case", "spec_module", "--repeat", "3", "--out", self.out)
        self.assertEqual(code, 0)
        self.assertEqual([c.args[-1] for c in rc.call_args_list], [1, 2, 3])
        with open(self.out) as f:
            self.assertEqual([r["repeat"] for r in json.load(f)], [1, 2, 3])

    def test_out_keeps_finished_rows_when_the_run_is_interrupted(self):
        results = [(_row(), None, None), KeyboardInterrupt()]
        with mock.patch.object(evals, "run_case", side_effect=results):
            with self.assertRaises(KeyboardInterrupt):
                self.main("--case", "spec_module", "--repeat", "2", "--out", self.out)
        with open(self.out) as f:
            self.assertEqual(len(json.load(f)), 1)

    def test_out_in_missing_dir_fails_before_any_run(self):
        with mock.patch.object(evals, "run_case") as rc:
            code, out = self.main("--case", "spec_module", "--out", os.path.join(self.tmp.name, "no", "r.json"))
        self.assertEqual(code, 1)
        self.assertIn("Cannot write --out file", out)
        rc.assert_not_called()

    def test_out_keeps_an_existing_file_until_the_first_row(self):
        with open(self.out, "w") as f:
            f.write("old results")
        with mock.patch.object(evals, "run_case", side_effect=KeyboardInterrupt()):
            with self.assertRaises(KeyboardInterrupt):
                self.main("--case", "spec_module", "--out", self.out)
        with open(self.out) as f:
            self.assertEqual(f.read(), "old results")
        self.assertFalse(os.path.exists(self.out + ".tmp"))

    def test_out_temp_files_do_not_clobber_a_file_named_like_them(self):
        """The probe and the atomic write use fresh temp names, so a file at <out>.tmp is left alone
        and no temp file is left behind."""
        with open(self.out + ".tmp", "w") as f:
            f.write("mine")
        with mock.patch.object(evals, "run_case", side_effect=lambda *a: (_row(repeat=a[-1]), None, None)):
            code, _ = self.main("--case", "spec_module", "--out", self.out)
        self.assertEqual(code, 0)
        with open(self.out + ".tmp") as f:
            self.assertEqual(f.read(), "mine")
        self.assertEqual(sorted(os.listdir(self.tmp.name)), ["rows.json", "rows.json.tmp"])

    def test_repeated_case_and_provider_names_run_once(self):
        with mock.patch.object(evals, "run_case", side_effect=lambda *a: (_row(repeat=a[-1]), None, None)) as rc:
            code, _ = self.main("--provider", "fake", "--provider", "fake", "--case", "spec_module",
                                "--case", "write_tests", "--case", "spec_module")
        self.assertEqual(code, 0)
        self.assertEqual(evals.smoke.load_providers.call_args[0][0], ["fake"])
        self.assertEqual([c.args[2].name for c in rc.call_args_list], ["spec_module", "write_tests"])

    def test_out_write_failure_mid_run_keeps_going(self):
        real = evals.write_rows
        calls = []

        def flaky(path, rows, keys):
            calls.append(len(rows))
            if rows:
                raise OSError("disk full")
            return real(path, rows, keys)

        with mock.patch.object(evals, "write_rows", side_effect=flaky), \
                mock.patch.object(evals, "run_case", side_effect=lambda *a: (_row(repeat=a[-1]), None, None)):
            buf_err = io.StringIO()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf_err):
                code = evals.main(["--case", "spec_module", "--repeat", "2", "--out", self.out])
        self.assertEqual(code, 0)
        self.assertIn("could not write", buf_err.getvalue())
        self.assertIn("Per case", buf.getvalue())
        self.assertNotIn("wrote %s" % self.out, buf.getvalue())
        self.assertIn("could not write %s" % self.out, buf.getvalue())

    def test_changed_files_ignores_repo_fsmonitor_and_git_dir(self):
        repo = Path(self.tmp.name) / "repo"
        repo.mkdir()
        env = dict(os.environ, **isolated_git_env(self.tmp.name))
        evals.git(repo, "init", "-q", env=env)
        marker = Path(self.tmp.name) / "marker"
        hook = Path(self.tmp.name) / "hook.sh"
        hook.write_text("#!/bin/sh\ntouch %s\n" % marker)
        hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
        subprocess.run(["git", "config", "core.fsmonitor", str(hook)], cwd=str(repo), check=True, env=env)
        (repo / "a.txt").write_text("x")
        env["GIT_DIR"] = os.path.join(self.tmp.name, "elsewhere")
        self.assertEqual(evals.changed_files(repo, env), 1)
        self.assertFalse(marker.exists())

    def test_changed_files_error_does_not_lose_the_score(self):
        result = AgentResult(status="done", summary="s", limit=None, error=None, check=None, steps=1,
                             seconds=0.1, input_tokens=1, output_tokens=1)
        case = eval_cases.CASES_BY_NAME["spec_module"]
        broken = subprocess.CalledProcessError(128, ["git", "status"])
        with mock.patch.object(evals.smoke, "run_agent", return_value=result), \
                mock.patch.object(evals, "changed_files", side_effect=broken), \
                mock.patch.object(evals, "run_hidden", return_value=(True, "ok")):
            row, _, _ = evals.run_case(PROFILE, FAKE_KEY, case, evals.smoke.load_providers()[0], [],
                                       [FAKE_KEY], False, 1)
        self.assertEqual((row["passed"], row["changed_files"], row["error"]), (True, None, None))

    def test_agent_and_hidden_check_get_a_throwaway_home_and_tmpdir(self):
        result = AgentResult(status="done", summary="s", limit=None, error=None, check=None, steps=1,
                             seconds=0.1, input_tokens=1, output_tokens=1)
        case = eval_cases.CASES_BY_NAME["spec_module"]
        seen = {}

        def agent(profile, key, repo, *args, **kwargs):
            seen["repo"], seen["agent"] = Path(repo), kwargs["env"]
            self.assertTrue(all(os.path.isdir(kwargs["env"][n]) for n in ("HOME", "TMPDIR")))
            return result

        def hidden(case, repo, env):
            seen["hidden"] = env
            return True, "ok"

        with mock.patch.object(evals.smoke, "run_agent", side_effect=agent), \
                mock.patch.object(evals, "run_hidden", side_effect=hidden):
            row, _, _ = evals.run_case(PROFILE, FAKE_KEY, case, evals.smoke.load_providers()[0], [],
                                       [FAKE_KEY], False, 1)
        self.assertTrue(row["passed"], row)
        self.assertEqual(seen["agent"], seen["hidden"])
        for name in ("HOME", "TMPDIR"):
            self.assertEqual(Path(seen["agent"][name]).parent, seen["repo"].parent)
            self.assertNotEqual(seen["agent"][name], os.environ.get(name))
        self.assertFalse(seen["repo"].parent.exists())  # removed with the run's base dir

    def test_write_rows_redacts_keys_that_json_would_escape(self):
        key = 'sk-a"b\\c-123456'
        row = _row(error="provider said " + key)
        evals.write_rows(self.out, [row], [key])
        with open(self.out) as f:
            text = f.read()
        self.assertEqual(json.loads(text)[0]["error"], "provider said ***")
        self.assertFalse(os.path.exists(self.out + ".tmp"))

    def test_hidden_check_crash_is_recorded_and_printed(self):
        result = AgentResult(status="done", summary="s", limit=None, error=None, check=None, steps=1,
                             seconds=0.1, input_tokens=1, output_tokens=1)
        case = eval_cases.CASES_BY_NAME["spec_module"]
        with mock.patch.object(evals.smoke, "run_agent", return_value=result), \
                mock.patch.object(evals, "run_hidden", side_effect=OSError("boom")):
            row, _, _ = evals.run_case(PROFILE, FAKE_KEY, case, evals.smoke.load_providers()[0], [],
                                       [FAKE_KEY], False, 1)
        self.assertEqual((row["status"], row["hidden_passed"], row["passed"]), ("done", None, False))
        self.assertEqual(row["error"], "OSError: boom")
        with mock.patch.object(evals, "run_case", return_value=(row, None, None)):
            _, out = self.main("--case", "spec_module")
        self.assertIn("fake spec_module #1 done: OSError: boom", out)

    def test_summary_rows_count_provider_errors_apart(self):
        """Provider failures are counted in their own column and left out of the pass rate; a group
        with only provider errors has no rate."""
        rows = [_row(hidden_passed=True), _row(status="error", error="HTTP 429", provider_error=True), _row(),
                _row(case="write_tests", status="error", error="HTTP 500", provider_error=True),
                _row(case="debug_symptom", status="limit_reached", hidden_passed=True)]
        self.assertEqual(evals.summary_rows(rows, "case"), [
            ("fake", "spec_module", "3", "1", "2", "1", "1", "50%"),
            ("fake", "write_tests", "1", "1", "0", "0", "0", "-"),
            ("fake", "debug_symptom", "1", "0", "0", "1", "0", "0%"),
        ])

    def test_summary_rows_count_model_errors_as_failures(self):
        """Status error is also the model's failure (format errors, a check that cannot run): only
        rows flagged provider_error leave the rate."""
        model_error = _row(status="error", error="Stopped after 3 consecutive format errors")
        self.assertEqual(evals.summary_rows([_row(hidden_passed=True), model_error], "case"),
                         [("fake", "spec_module", "2", "0", "1", "1", "1", "50%")])
        provider = _row(status="error", error="HTTP 429", provider_error=True)
        self.assertEqual(evals.summary_rows([_row(hidden_passed=True), provider], "case"),
                         [("fake", "spec_module", "2", "1", "1", "1", "1", "100%")])

    def test_run_case_records_provider_error(self):
        case = eval_cases.CASES_BY_NAME["spec_module"]
        for flag, status in ((True, 429), (False, 400)):
            result = AgentResult(status="error", summary="", limit=None, error="x", check=None, steps=1,
                                 seconds=0.1, input_tokens=1, output_tokens=1, provider_error=flag,
                                 http_status=status)
            with self.subTest(provider_error=flag), \
                    mock.patch.object(evals.smoke, "run_agent", return_value=result), \
                    mock.patch.object(evals, "run_hidden", return_value=(False, "")):
                row, _, _ = evals.run_case(PROFILE, FAKE_KEY, case, evals.smoke.load_providers()[0], [],
                                           [FAKE_KEY], False, 1)
                self.assertEqual((row["provider_error"], row["http_status"]), (flag, status))

    def test_write_rows_keeps_the_file_mode(self):
        """An existing --out file keeps its mode; a new one gets the usual 0o666 minus the umask."""
        with open(self.out, "w") as f:
            f.write("old")
        os.chmod(self.out, 0o640)
        evals.write_rows(self.out, [_row()], [])
        self.assertEqual(stat.S_IMODE(os.stat(self.out).st_mode), 0o640)
        os.unlink(self.out)
        old = os.umask(0o022)
        try:
            evals.write_rows(self.out, [_row()], [])
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(os.stat(self.out).st_mode), 0o644)

    def test_output_tail_does_not_cut_a_key_in_half(self):
        text = "a" * 100 + FAKE_KEY + "b" * (evals.OUTPUT_TAIL_CHARS - 10)
        self.assertIn(FAKE_KEY[-10:], text[-evals.OUTPUT_TAIL_CHARS:])  # a raw cut would leak this piece
        self.assertNotIn(FAKE_KEY[-10:], evals.output_tail(text, [FAKE_KEY]))
        self.assertEqual(evals.output_tail("x " + FAKE_KEY, [FAKE_KEY]), "x ***")


if __name__ == "__main__":
    unittest.main()
