"""Agent loop and check loop.

Control flow is ported from mini-swe-agent's DefaultAgent
(https://github.com/SWE-agent/mini-swe-agent, MIT, Copyright (c) 2025 Kilian A. Lieret
and Carlos E. Jimenez): run() loops step() (query + execute) until the run ends, limits are
checked before each model call, consecutive format errors are counted and capped, and the
trajectory is saved after every step.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .config import Limits
from .llm import DeadlineReached, LLMError
from .prompts import SYSTEM_PROMPT
from .shell import run_command, truncate_middle
from .tools import (TOOL_SCHEMAS, ToolContext, ToolError, file_problem, resolve_in_workdir, run_tool,
                    scrub_cuts)
from .tools import redact as _redact

TOOL_RESULT_MAX_CHARS = 30_000
MUTATING_TOOLS = ("edit", "write")  # a failed call to one of these blocks a finish in the same response
KNOWN_TOOLS = frozenset(t["function"]["name"] for t in TOOL_SCHEMAS)
UNRESOLVED_NOTE = "\n\n[harness] These files lack the change of an edit or write that failed: %s"
CHECK_TAIL_CHARS = 4_000

FORMAT_ERROR_MESSAGE = (
    "Your last reply did not call a tool. Call one or more of the available tools. "
    "If you are done, call finish with a short summary of what you changed."
)


@dataclass
class CheckResult:
    command: str
    exit_code: int
    output_tail: str
    attempts: int


@dataclass
class AgentResult:
    status: str
    summary: str
    limit: Optional[str]
    error: Optional[str]
    check: Optional[CheckResult]
    steps: int
    seconds: float
    input_tokens: int
    output_tokens: int
    provider_error: bool = False  # status error because the provider failed, not the model
    http_status: Optional[int] = None  # the HTTP status of the provider error that ended the run


class _Stop(Exception):
    """Control flow: ends the run with the given status."""

    def __init__(self, status: str, *, limit: Optional[str] = None, error: Optional[str] = None,
                 check_cut: bool = False, provider: bool = False, http_status: Optional[int] = None):
        super().__init__(status)
        self.status = status
        self.limit = limit
        self.error = error
        self.check_cut = check_cut  # the run's time limit cut the check short: not a check failure
        self.provider = provider  # the provider failed (LLMError), not the model or the harness
        self.http_status = http_status


def _provider_failure(status: Optional[int]) -> bool:
    """Whether a model call that failed with this HTTP status is the provider's failure: no status
    (a network error), below 400, 401, 402 (out of credits), 403, 404, 408 (request timeout), 429
    or 500 and up. Other 4xx (400, 413, 422) reject the request the run built, so they count
    against the run."""
    return status is None or status < 400 or status in (401, 402, 403, 404, 408, 429) or status >= 500


def _file_bytes(workdir: Path, path: object) -> Optional[bytes]:
    """The file's bytes, or None when the file tools would not read it (missing, outside the
    workdir, a FIFO, over the size limit, or a path os calls reject, such as one with a NUL)."""
    try:
        target = resolve_in_workdir(workdir, path)
        return None if file_problem(target) else target.read_bytes()
    except (TypeError, ValueError, ToolError, OSError):
        return None


def _landed(workdir: Path, name: str, args: dict, at_failure: Optional[bytes]) -> bool:
    """Whether a failed edit's or write's change is in its file now. at_failure is the file's
    bytes when the call failed: an edit counts only if the file changed since, because an
    unchanged file cannot tell a redone edit from one whose old_text never matched (a failed
    deletion leaves old_text absent too). Line endings are not compared."""
    data = _file_bytes(workdir, args.get("path"))
    if data is None:
        return False
    try:
        text = data.decode("utf-8").replace("\r\n", "\n")
    except UnicodeDecodeError:
        return False
    if name == "write":
        content = args.get("content")
        return isinstance(content, str) and text == content.replace("\r\n", "\n")
    if data == at_failure:
        return False
    edits = args.get("edits")
    if not isinstance(edits, list) or not edits:
        return False
    for edit in edits:
        old = edit.get("old_text") if isinstance(edit, dict) else None
        new = edit.get("new_text") if isinstance(edit, dict) else None
        if not isinstance(old, str) or not isinstance(new, str):
            return False
        old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        if (new and new not in text) or (old and old not in new and old in text):
            return False
    return True


def _label(name: str, args: dict, scrub: Callable[[str], str]) -> str:
    hint = ""
    if isinstance(args, dict):
        for key in ("path", "command", "summary"):
            value = args.get(key)
            if isinstance(value, str) and value:
                hint = scrub(value.splitlines()[0])[:80]  # redact before cutting
                break
    return "%s: %s" % (name, hint) if hint else name


class Agent:
    def __init__(
        self,
        client,
        ctx: ToolContext,
        limits: Limits,
        *,
        check_command: Optional[str] = None,
        max_check_failures: int = 3,
        max_consecutive_format_errors: int = 3,
        check_timeout: int = 300,
        on_step: Optional[Callable[[int, str], None]] = None,
        trajectory_path: Optional[Path] = None,
        clock: Callable[[], float] = time.monotonic,
        redact: Sequence[str] = (),
    ):
        self.client = client
        self.ctx = ctx
        self.limits = limits
        self.check_command = check_command
        self.max_check_failures = max_check_failures
        self.max_consecutive_format_errors = max_consecutive_format_errors
        self.check_timeout = check_timeout
        self.on_step = on_step
        self.trajectory_path = trajectory_path
        self.clock = clock
        self.redact = tuple(redact)  # secret values scrubbed from everything the model or result sees
        self.messages: List[dict] = []
        self.steps = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.check: Optional[CheckResult] = None
        self.summary = ""
        self._format_errors = 0
        # edits and writes that failed: (name, args, the file's bytes at that moment)
        self._failed_calls: List[Tuple[str, dict, Optional[bytes]]] = []
        self._start = 0.0
        self._status = "running"

    # -- public --------------------------------------------------------------------------

    def run(self, task_message: str) -> AgentResult:
        self._start = self.clock()
        self.messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self._scrub(task_message)},
        ]
        stop: Optional[_Stop] = None
        while stop is None:
            try:
                self._step()
            except _Stop as exc:
                stop = exc
            except Exception as exc:  # run() never raises: any unexpected failure ends the run
                stop = _Stop("error", error="%s: %s" % (type(exc).__name__, exc))
            else:
                self._save()
        return self._finish_run(stop)

    # -- loop ----------------------------------------------------------------------------

    def _step(self) -> None:
        completion = self._query()
        self._execute(completion)

    def _query(self):
        self._check_cancel()
        self._check_limits()
        self.steps += 1
        deadline = self._start + self.limits.max_seconds
        try:
            completion = self.client.complete(self.messages, TOOL_SCHEMAS, deadline,
                                              cancel=self.ctx.cancel_event)
        except LLMError as exc:
            if self.ctx.cancel_event.is_set():  # cancelled while waiting to retry
                raise _Stop("cancelled")
            if isinstance(exc, DeadlineReached):  # the run's time ran out, not a provider failure
                raise _Stop("limit_reached", limit="max_seconds", error=str(exc))
            raise _Stop("error", error=str(exc), provider=_provider_failure(exc.status),
                        http_status=exc.status)
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        self.messages.append(self._scrub_message(completion.message))
        return completion

    def _check_cancel(self) -> None:
        if self.ctx.cancel_event.is_set():
            raise _Stop("cancelled")

    def _check_limits(self) -> None:
        if self.steps >= self.limits.max_steps:
            raise _Stop("limit_reached", limit="max_steps")
        if self.clock() - self._start >= self.limits.max_seconds:
            raise _Stop("limit_reached", limit="max_seconds")
        if self.input_tokens + self.output_tokens >= self.limits.max_tokens_total:
            raise _Stop("limit_reached", limit="max_tokens_total")

    def _time_left(self) -> float:
        return self._start + self.limits.max_seconds - self.clock()

    def _timeout(self, limit: int) -> int:
        """limit, clamped to the run's remaining time (at least 1 s), so a command cannot outlast it."""
        return max(1, min(limit, int(self._time_left())))

    def _scrub(self, text: str) -> str:
        return _redact(text, self.redact)

    def _scrub_output(self, text: str) -> str:
        """Tool and check output: redact, then clear secret pieces that truncation left at cuts."""
        return scrub_cuts(self._scrub(text), self.redact)

    def _scrub_message(self, message: dict) -> dict:
        # Stored copy only; tool calls still run with the model's raw arguments.
        return json.loads(self._scrub(json.dumps(message))) if self.redact else message

    def _tool_message(self, call_id: str, content: str) -> None:
        self.messages.append(
            {"role": "tool", "tool_call_id": call_id,
             "content": truncate_middle(self._scrub_output(content), TOOL_RESULT_MAX_CHARS)}
        )

    def _progress(self, label: str) -> None:
        if self.on_step is not None:
            self.on_step(self.steps, label)

    def _execute(self, completion) -> None:
        calls = completion.tool_calls
        if not calls:
            self._progress("no tool call")
            self._format_error(FORMAT_ERROR_MESSAGE)
            return
        bad_format = False
        pending_stop: Optional[_Stop] = None
        finished = False
        failed: List[Tuple[str, dict, Optional[bytes]]] = []  # this response's failed edits and writes
        unchecked = False  # a failed call whose change cannot be looked for: malformed, no path, unknown tool
        skip_message = "This call was not run: finish was already called in this response."
        for i, call in enumerate(calls):
            if finished:
                self._tool_message(call.id, skip_message)
                continue
            if self.ctx.cancel_event.is_set():
                for rest in calls[i:]:
                    self._tool_message(rest.id, "This call was not run: the run was cancelled.")
                raise _Stop("cancelled")
            if call.name == "bash" and self._time_left() <= 0:
                for rest in calls[i:]:
                    self._tool_message(rest.id, "This call was not run: the run's time limit was reached.")
                raise _Stop("limit_reached", limit="max_seconds")
            try:
                args = json.loads(call.arguments) if call.arguments.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as exc:
                bad_format = True
                unchecked = unchecked or call.name in MUTATING_TOOLS or call.name not in KNOWN_TOOLS
                self._progress("%s: invalid arguments" % call.name)
                self._tool_message(call.id, "Error: invalid JSON arguments: %s" % exc)
                continue
            self._progress(self._scrub(_label(call.name, args, self._scrub)))
            if call.name == "finish" and (unchecked or not all(
                    _landed(self.ctx.workdir, *f) for f in failed)):
                # Finishing on top of a failed edit would report work that did not happen.
                finished = True
                skip_message = "This call was not run: it came after a finish that was refused."
                self._tool_message(call.id, "This finish was not run: an earlier edit, write or unknown "
                                   "tool call in this response failed. Read its error, fix it, then "
                                   "call finish again.")
            elif call.name == "finish":
                finished = True
                pending_stop = self._handle_finish(call.id, args)
            else:
                output, ok = self._run_tool(call.name, args)
                if call.name in MUTATING_TOOLS and not ok:
                    if isinstance(args.get("path"), str) and args["path"]:
                        entry = (call.name, args, _file_bytes(self.ctx.workdir, args["path"]))
                        failed.append(entry)
                        self._failed_calls.append(entry)
                    else:
                        unchecked = True
                elif call.name not in KNOWN_TOOLS:
                    unchecked = True  # maybe a misnamed edit
                self._tool_message(call.id, output)
        if pending_stop is not None:
            raise pending_stop
        if bad_format:
            self._count_format_error()
        else:
            self._format_errors = 0

    def _run_tool(self, name: str, args: dict) -> Tuple[str, bool]:
        """The tool's output for the model, and whether the call succeeded."""
        ctx = self.ctx
        if name == "bash":
            ctx = dataclasses.replace(ctx, bash_max_timeout=self._timeout(ctx.bash_max_timeout))
        try:
            return run_tool(name, args, ctx), True
        except ToolError as exc:
            return "Error: %s" % exc, False
        except Exception as exc:  # unexpected tool failure is reported to the model, not fatal
            return "Error: %s: %s" % (type(exc).__name__, exc), False

    def _format_error(self, user_message: str) -> None:
        self.messages.append({"role": "user", "content": user_message})
        self._count_format_error()

    def _count_format_error(self) -> None:
        self._format_errors += 1
        if 0 < self.max_consecutive_format_errors <= self._format_errors:
            raise _Stop("error", error="Stopped after %d consecutive format errors (no valid tool call)"
                        % self._format_errors)

    # -- finish and check loop -----------------------------------------------------------

    def _handle_finish(self, call_id: str, args: dict) -> Optional[_Stop]:
        summary = args.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            self._tool_message(call_id, "Error: finish requires a non-empty 'summary' string. Call finish again with one.")
            return None
        self.summary = self._scrub(summary)
        if not self.check_command:
            self._tool_message(call_id, "Finished.")
            return _Stop("done")
        attempts = (self.check.attempts if self.check else 0) + 1
        if self._time_left() <= 0:
            self._tool_message(call_id, "The run's time limit was reached, so the check was not run.")
            return _Stop("limit_reached", limit="max_seconds")
        timeout = self._timeout(self.check_timeout)
        try:
            res = run_command(
                self.check_command, str(self.ctx.workdir), timeout, self.ctx.cancel_event,
                env=self.ctx.env,
            )
        except OSError as exc:
            self._tool_message(call_id, "Error: cannot run check command: %s" % exc)
            return _Stop("error", error="cannot run check command: %s" % (exc.strerror or exc))
        output = self._scrub_output(res.output)
        if res.timed_out:
            output += "\n[check timed out after %ds]" % timeout
        self.check = CheckResult(self.check_command, res.returncode, output[-CHECK_TAIL_CHARS:], attempts)
        if res.cancelled:
            self._tool_message(call_id, "The check was cancelled.")
            return _Stop("cancelled")
        if res.timed_out and timeout < self.check_timeout:
            self._tool_message(call_id, "The run's time limit was reached while the check was running.")
            return _Stop("limit_reached", limit="max_seconds", check_cut=True)
        if res.returncode == 0 and not res.timed_out:
            self._tool_message(call_id, "Check passed. Finished.")
            return _Stop("done")
        if attempts >= self.max_check_failures:
            self._tool_message(call_id, "The check failed (exit code %d). No attempts left.\n%s"
                               % (res.returncode, self.check.output_tail))
            return _Stop("check_failed")
        self._tool_message(
            call_id,
            "The check failed (exit code %d). Fix it and call finish again.\n%s"
            % (res.returncode, self.check.output_tail),
        )
        return None

    # -- results -------------------------------------------------------------------------

    def _seconds(self) -> float:
        return self.clock() - self._start

    def _finish_run(self, stop: _Stop) -> AgentResult:
        status = stop.status
        if (status == "limit_reached" and not stop.check_cut and self.check is not None
                and self.check.exit_code != 0):
            status = "check_failed"
        self._status = status
        self._save()
        summary = self.summary
        missing = sorted({os.path.normpath(f[1]["path"]) for f in self._failed_calls
                          if not _landed(self.ctx.workdir, *f)})
        if summary and missing:
            # The summary is the model's word; say which files lack a change it tried to make.
            summary += UNRESOLVED_NOTE % ", ".join(self._scrub(p) for p in missing)
        return AgentResult(
            status=status,
            summary=summary,
            limit=stop.limit,
            error=stop.error,
            check=self.check,
            steps=self.steps,
            seconds=self._seconds(),
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            provider_error=stop.provider,
            http_status=stop.http_status,
        )

    def _save(self) -> None:
        try:
            self._write_trajectory()
        except Exception:  # a failing trajectory write must not break the run
            pass

    def _write_trajectory(self) -> None:
        if self.trajectory_path is None:
            return
        path = Path(self.trajectory_path)
        data = {
            "messages": self.messages,
            "stats": {
                "steps": self.steps,
                "seconds": self._seconds(),
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
            },
            "status": self._status,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(str(tmp), str(path))
