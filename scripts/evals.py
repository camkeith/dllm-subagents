#!/usr/bin/env python3
"""Live evals: run realistic delegation cases against each configured provider and score each run
with hidden checks the model never sees.

Usage: python3 scripts/evals.py [--provider NAME ...] [--case NAME ...] [--repeat N] [--keep] [--out FILE]

A run passes only when the agent's status is done AND the hidden check passed. Exits 0 even when
cases fail (it is a measurement tool); exits 1 only for setup errors.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import eval_cases
import smoke
from dllm.config import clamp_limits
from dllm.shell import _exited, _killpg
from dllm.tools import redact, run_env

HIDDEN_RUNNER = str(Path(__file__).resolve().parent / "eval_hidden_runner.py")
HIDDEN_TIMEOUT = 300  # write_tests alone runs the model's tests up to 4 times, 60 s each
HIDDEN_READ_BYTES = 64 << 10  # read back from each end of the runner's stdout, and stderr's end
OUTPUT_TAIL_CHARS = 2000
# Hooks and fsmonitor off: after a run, .git/config is model-controlled (as in dllm.snapshot).
GIT_CONFIG = ["-c", "user.name=dllm-evals", "-c", "user.email=evals@example.invalid",
              "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false"]
HEADER = ("provider", "model", "case", "category", "status", "steps", "seconds", "in_tok", "out_tok",
          "check", "hidden", "changed")


def git(repo, *args, env):
    """Run git in repo with env (the run's scrubbed environment) minus GIT_* overrides."""
    env = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    return subprocess.run(["git"] + GIT_CONFIG + list(args), cwd=str(repo), check=True, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True).stdout


def prepare_repo(case, repo, env):
    eval_cases.write_files(repo, eval_cases.starting_files(case))
    git(repo, "init", "-q", env=env)
    git(repo, "add", "-A", env=env)
    git(repo, "commit", "-q", "--no-verify", "-m", "starting files", env=env)


def changed_files(repo, env):
    out = git(repo, "status", "--porcelain", "--untracked-files=all", env=env)
    return len([line for line in out.splitlines() if line.strip()])


def _feed(pipe, data):
    try:
        with pipe:
            pipe.write(data)
    except OSError:  # the runner exited without reading it all; its exit code and output say why
        pass


def _read_ends(f, head, tail):
    """Up to head bytes from the start of file f and tail bytes from its end, decoded."""
    size = f.seek(0, os.SEEK_END)
    f.seek(0)
    if size <= head + tail:
        data = f.read()
    else:
        data = f.read(head) + b"\n[... output cut ...]\n"
        f.seek(size - tail)
        data += f.read(tail)
    return data.decode("utf-8", "replace")


def hidden_test_ids(sources):
    """module.Class.method for each test* method of each top-level class in the hidden sources
    (name -> source): the tests that must succeed for the hidden check to pass."""
    return ["%s.%s.%s" % (name, node.name, item.name)
            for name, source in sorted(sources.items()) for node in ast.parse(source).body
            if isinstance(node, ast.ClassDef) for item in node.body
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test")]


def run_hidden(case, repo, env):
    """Run the case's hidden tests in repo through the hidden runner, started with this interpreter
    (sys.executable, an absolute path), so no python3 the model put on env's PATH can stand in for it.
    The hidden modules' sources go to the runner on stdin and are never written into the repo, and
    the runner gets a fresh, empty bytecode cache, so no file the model left in the repo (and no
    process it left running) can stand in for them. Passes only when the runner exits 0 AND printed
    this run's nonce, which it does only when tests ran, all passed (every hidden test among them)
    and none was skipped. The runner
    caps every file it writes (its FILE_LIMIT), only the ends of its output are read, and
    its process group is always killed, even on Ctrl-C. Returns (passed, output)."""
    nonce = secrets.token_hex(16)
    sources = {rel[:-len(".py")].replace("/", "."): text for rel, text in case.hidden.files.items()}
    pycache = tempfile.mkdtemp(prefix="dllm-eval-pyc-")  # the harness's temp dir, not env's TMPDIR
    try:
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:  # files: no pipe to hang on
            proc = subprocess.Popen([sys.executable, "-I", "-S", "-X", "pycache_prefix=" + pycache,
                                     HIDDEN_RUNNER] + list(case.hidden.tests), cwd=str(repo), env=env,
                                    stdin=subprocess.PIPE, stdout=out, stderr=err, start_new_session=True)
            timed_out = False
            try:
                # A thread, so a runner that does not read its input cannot block the timeout below.
                threading.Thread(target=_feed, daemon=True, args=(
                    proc.stdin, (nonce + "\n" + json.dumps(sources) + "\n"
                                 + json.dumps(hidden_test_ids(sources)) + "\n").encode())).start()
                deadline = time.monotonic() + HIDDEN_TIMEOUT
                while not _exited(proc):
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    time.sleep(0.05)
            finally:
                # Also ends anything the tests left running in the group. Killed before the leader is
                # reaped (see dllm.shell._exited), so the pgid cannot have been recycled.
                _killpg(proc.pid)
                proc.wait()
            stdout = _read_ends(out, HIDDEN_READ_BYTES, HIDDEN_READ_BYTES)
            output = _read_ends(err, 0, HIDDEN_READ_BYTES) + stdout.replace(nonce, "")
    finally:
        shutil.rmtree(pycache, ignore_errors=True)
    passed = proc.returncode == 0 and not timed_out and nonce in stdout
    if timed_out:
        output += "\n[hidden check timed out after %ds]" % HIDDEN_TIMEOUT
    return passed, output


def output_tail(text, known_keys):
    """The last OUTPUT_TAIL_CHARS of text, redacted before the cut so the cut cannot split a key."""
    return redact(text, known_keys)[-OUTPUT_TAIL_CHARS:]


def check_out_path(path):
    """Fail on a --out path that cannot be written, without touching an existing file there."""
    path = Path(path)
    if path.is_dir():
        raise IsADirectoryError(21, "is a directory")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")
    os.close(fd)
    os.unlink(tmp)


def write_rows(path, rows, known_keys):
    """Write every row so far as JSON, replacing the file atomically. Values are redacted before
    encoding: JSON escaping could otherwise hide a key containing a quote or backslash. The file
    keeps the mode it had, or gets the usual 0o666 minus the umask (mkstemp alone makes it 0600)."""
    clean = [{k: redact(v, known_keys) if isinstance(v, str) else v for k, v in row.items()} for row in rows]
    path = Path(path)
    try:
        mode = stat.S_IMODE(os.stat(str(path)).st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".")  # unique: no clobbering
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            os.fchmod(f.fileno(), mode)
            f.write(json.dumps(clean, indent=2) + "\n")
        os.replace(tmp, str(path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def run_case(profile, key, case, settings, secret_names, known_keys, keep, repeat):
    base = Path(tempfile.mkdtemp(prefix="dllm-eval-%s-%s-" % (profile.name, case.name)))
    repo, traj = base / "repo", base / "trajectory.json"  # trajectory outside the repo: not a changed file
    row = OrderedDict([
        ("provider", profile.name), ("model", profile.model), ("case", case.name),
        ("category", case.category), ("repeat", repeat), ("status", "crashed"), ("steps", None),
        ("seconds", None), ("input_tokens", None), ("output_tokens", None), ("check_exit", None),
        ("hidden_passed", None), ("changed_files", None), ("passed", False), ("error", None),
        ("provider_error", False), ("http_status", None), ("summary", None), ("hidden_output", None),
    ])
    env = run_env(secret_names, settings.pass_env)
    # The agent and the hidden check get a HOME and TMPDIR inside base, so the user's home and the
    # other (kept) runs are not the obvious place to look. git keeps env.
    agent_env = dict(env, HOME=str(base / "home"), TMPDIR=str(base / "tmp"))
    try:
        for path in (repo, base / "home", base / "tmp"):
            path.mkdir()
        prepare_repo(case, repo, env)
        limits = clamp_limits(settings.limits, case.limits.get("max_steps"), case.limits.get("max_seconds"))
        result = smoke.run_agent(profile, key, repo, case.task, case.check, secret_names, limits, traj,
                                 known_keys, settings.pass_env, case.hint_files, env=agent_env)
        row.update(status=result.status, steps=result.steps, seconds=round(result.seconds, 1),
                   input_tokens=result.input_tokens, output_tokens=result.output_tokens,
                   check_exit=result.check.exit_code if result.check else None,
                   error=result.error or result.limit, provider_error=result.provider_error,
                   http_status=result.http_status, summary=result.summary)
        try:
            row["changed_files"] = changed_files(repo, env)
        except (subprocess.CalledProcessError, OSError):  # e.g. the model broke .git; still score it
            pass
        passed, output = run_hidden(case, repo, agent_env)
        row["hidden_passed"] = passed
        row["hidden_output"] = output_tail(output, known_keys)
        row["passed"] = result.status == "done" and passed
    except Exception as exc:
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
    finally:
        if not keep:
            shutil.rmtree(str(base), ignore_errors=True)
    return row, repo, traj


def _cell(value):
    return "-" if value is None else str(value)


def table_row(row):
    hidden = {True: "pass", False: "FAIL", None: "-"}[row["hidden_passed"]]
    return (row["provider"], row["model"], row["case"], row["category"], row["status"],
            _cell(row["steps"]), _cell(row["seconds"]), _cell(row["input_tokens"]),
            _cell(row["output_tokens"]), _cell(row["check_exit"]), hidden, _cell(row["changed_files"]))


def print_table(header, rows):
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip())


def summary_rows(rows, field):
    """Per (provider, field) totals: runs, errors (provider failures only, such as a rate limit; a
    run the model ended in status error, such as one stopped for format errors, is a failed run),
    done, hidden passes, passes, and pass rate (passes / (runs - errors), "-" when that is 0)."""
    groups = OrderedDict()
    for row in rows:
        g = groups.setdefault((row["provider"], row[field]), [0, 0, 0, 0, 0])
        g[0] += 1
        g[1] += bool(row["provider_error"])
        g[2] += row["status"] == "done"
        g[3] += bool(row["hidden_passed"])
        g[4] += row["passed"]
    return [(provider, name, str(runs), str(errors), str(done), str(hidden), str(passed),
             "%d%%" % (100 * passed // (runs - errors)) if runs > errors else "-")
            for (provider, name), (runs, errors, done, hidden, passed) in groups.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", action="append", metavar="NAME")
    parser.add_argument("--case", action="append", metavar="NAME",
                        help="one of: %s" % ", ".join(c.name for c in eval_cases.CASES))
    parser.add_argument("--repeat", type=int, default=1, metavar="N")
    parser.add_argument("--keep", action="store_true", help="keep each workdir and trajectory")
    parser.add_argument("--out", metavar="FILE", help="write every row as JSON")
    args = parser.parse_args(argv)

    if args.repeat < 1:
        print("--repeat must be at least 1")
        return 1
    names = list(OrderedDict.fromkeys(args.case or [c.name for c in eval_cases.CASES]))  # dedupe, keep order
    unknown = [n for n in names if n not in eval_cases.CASES_BY_NAME]
    if unknown:
        print("Unknown case(s): %s (known: %s)" % (", ".join(unknown),
                                                   ", ".join(c.name for c in eval_cases.CASES)))
        return 1
    cases = [eval_cases.CASES_BY_NAME[n] for n in names]
    try:
        settings, keyed, secret_names, known_keys = smoke.load_providers(
            list(OrderedDict.fromkeys(args.provider)) if args.provider else None)
    except smoke.SetupError as exc:
        print(exc)
        return 1

    if args.out:
        try:
            check_out_path(args.out)  # a bad path fails here, before any paid run
        except OSError as exc:
            print("Cannot write --out file %s: %s" % (args.out, exc.strerror or exc))
            return 1
    rows, kept, out_ok = [], [], True
    for profile, key in keyed:
        for case in cases:
            for repeat in range(1, args.repeat + 1):
                print("running %s %s #%d ..." % (profile.name, case.name, repeat), file=sys.stderr, flush=True)
                row, repo, traj = run_case(profile, key, case, settings, secret_names, known_keys,
                                           args.keep, repeat)
                rows.append(row)
                if args.out:  # after every run, so a crash or Ctrl-C keeps the finished rows
                    try:
                        write_rows(args.out, rows, known_keys)
                        out_ok = True
                    except OSError as exc:  # keep running; the table below still has every row
                        out_ok = False
                        print("could not write %s: %s" % (args.out, exc), file=sys.stderr)
                if args.keep:
                    kept.append(("%s %s #%d" % (profile.name, case.name, repeat), repo, traj))

    def show(text):
        print(redact(text, known_keys))

    print_table(HEADER, [table_row(r) for r in rows])
    print()
    print("Per case (pass = status done and hidden check passed; rate leaves out provider errors):")
    print_table(("provider", "case", "runs", "errors", "done", "hidden", "pass", "rate"),
                summary_rows(rows, "case"))
    print()
    print("Per category:")
    print_table(("provider", "category", "runs", "errors", "done", "hidden", "pass", "rate"),
                summary_rows(rows, "category"))
    problems = [r for r in rows if r["error"] and not r["passed"]]
    if problems:
        print()
    for r in problems:
        show("%s %s #%d %s: %s" % (r["provider"], r["case"], r["repeat"], r["status"], r["error"]))
    for label, repo, traj in kept:
        print("kept %s: %s" % (label, repo))
        print("trajectory %s: %s" % (label, traj))
    if args.out:
        print(("wrote %s" if out_ok else "could not write %s (see the errors above)") % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
