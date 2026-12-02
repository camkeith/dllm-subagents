from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from dllm import agent as agent_mod
from dllm.agent import Agent
from dllm.config import Limits, Profile
from dllm.llm import ChatClient, Completion, LLMError
from dllm.prompts import SYSTEM_PROMPT
from dllm.shell import CommandResult
from dllm.tools import ToolContext, scrubbed_env

from helpers import FakeClient, tool_completion


def finish(summary="done", **kw):
    return tool_completion(("finish", {"summary": summary}), **kw)


def write(path, content="x"):
    return tool_completion(("write", {"path": path, "content": content}))


def text_only(text="thinking"):
    return Completion(
        content=text, tool_calls=[], input_tokens=10, output_tokens=5, finish_reason="stop",
        message={"role": "assistant", "content": text},
    )


class AgentTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.workdir = self.dir / "work"
        self.workdir.mkdir()
        self.cancel = threading.Event()
        self.ctx = ToolContext(workdir=self.workdir, cancel_event=self.cancel)

    def agent(self, script, limits=None, **kw):
        self.client = FakeClient(script)
        return Agent(self.client, self.ctx, limits or Limits(), **kw)

    def test_finish_without_check(self):
        res = self.agent([finish("did it")]).run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.summary, "did it")
        self.assertEqual(res.steps, 1)

    def test_tools_then_finish(self):
        agent = self.agent([write("a.txt", "hi"), finish()])
        res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual((self.workdir / "a.txt").read_text(), "hi")
        self.assertEqual(self.client.calls[1][-1]["role"], "tool")

    def test_tool_message_per_call(self):
        c = tool_completion(
            ("write", {"path": "a.txt", "content": "1"}), ("write", {"path": "b.txt", "content": "2"})
        )
        agent = self.agent([c, finish()])
        agent.run("task")
        tool_msgs = [m for m in self.client.calls[1] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], [t.id for t in c.tool_calls])

    def test_tool_error_reported_to_model(self):
        agent = self.agent([tool_completion(("read", {"path": "missing.txt"})), finish()])
        res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertTrue(self.client.calls[1][-1]["content"].startswith("Error:"))

    def test_unexpected_exception_becomes_tool_message(self):
        agent = self.agent([tool_completion(("read", {"path": "a"})), finish()])
        with mock.patch("dllm.agent.run_tool", side_effect=ValueError("embedded null byte")):
            res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(self.client.calls[1][-1]["content"], "Error: ValueError: embedded null byte")

    def test_tool_result_capped(self):
        agent = self.agent([tool_completion(("read", {"path": "a"})), finish()])
        with mock.patch("dllm.agent.run_tool", return_value="y" * 100_000):
            agent.run("task")
        content = self.client.calls[1][-1]["content"]
        self.assertLess(len(content), 31_000)
        self.assertIn("characters cut", content)

    def test_no_tool_calls_is_format_error(self):
        res = self.agent([text_only(), finish()]).run("task")
        self.assertEqual(res.status, "done")
        last = self.client.calls[1][-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("call a tool", last["content"])
        self.assertIn("finish", last["content"])
        self.assertIn("one or more", last["content"])  # agrees with the prompt's batching rule

    def test_repeated_format_errors(self):
        res = self.agent([text_only(), text_only(), text_only()]).run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("format", res.error)
        self.assertFalse(res.provider_error)  # the model's failure, not the provider's

    def test_format_error_counter_resets(self):
        script = [text_only(), text_only(), write("a.txt"), text_only(), text_only(), finish()]
        res = self.agent(script).run("task")
        self.assertEqual(res.status, "done")

    def test_malformed_arguments(self):
        agent = self.agent([tool_completion(("write", "{not json")), finish()])
        res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertTrue(self.client.calls[1][-1]["content"].startswith("Error: invalid JSON arguments"))

    def test_malformed_arguments_repeated_ends_run(self):
        bad = lambda: tool_completion(("write", "{not json"))
        res = self.agent([bad(), bad(), bad()]).run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("format", res.error)

    def test_unknown_tool_name(self):
        agent = self.agent([tool_completion(("delete_everything", {})), finish()])
        agent.run("task")
        self.assertIn("unknown tool", self.client.calls[1][-1]["content"])

    def test_finish_without_summary_is_tool_error(self):
        agent = self.agent([tool_completion(("finish", {})), finish("ok")])
        res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.summary, "ok")
        self.assertTrue(self.client.calls[1][-1]["content"].startswith("Error:"))

    def test_step_limit(self):
        script = [write("a.txt"), write("b.txt"), write("c.txt")]
        res = self.agent(script, Limits(max_steps=2)).run("task")
        self.assertEqual(res.status, "limit_reached")
        self.assertEqual(res.limit, "max_steps")
        self.assertEqual(res.steps, 2)

    def test_time_limit(self):
        now = [0.0]

        def jump(messages):
            now[0] = 1000.0
            return write("a.txt")

        res = self.agent([jump, finish()], Limits(max_seconds=300), clock=lambda: now[0]).run("task")
        self.assertEqual(res.status, "limit_reached")
        self.assertEqual(res.limit, "max_seconds")
        self.assertEqual(self.client.deadlines[0], 300.0)

    def test_bash_and_check_timeouts_clamped_to_time_left(self):
        now = [0.0]

        def late(messages):
            now[0] = 292.5
            return tool_completion(("bash", {"command": "true", "timeout": 120}))

        ok = CommandResult(output="", returncode=0, timed_out=False, cancelled=False)
        with mock.patch("dllm.tools.run_command", return_value=ok) as bash_run, \
                mock.patch("dllm.agent.run_command", return_value=ok) as check_run:
            res = self.agent([late, finish()], Limits(max_seconds=300), clock=lambda: now[0],
                             check_command="make test").run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(bash_run.call_args[0][2], 7)
        self.assertEqual(check_run.call_args[0][2], 7)

    def test_timeout_floor_is_one_second(self):
        now = [0.0]

        def late(messages):
            now[0] = 299.6
            return tool_completion(("bash", {"command": "true"}))

        ok = CommandResult(output="", returncode=0, timed_out=False, cancelled=False)
        with mock.patch("dllm.tools.run_command", return_value=ok) as bash_run:
            self.agent([late], Limits(max_seconds=300), clock=lambda: now[0]).run("task")
        self.assertEqual(bash_run.call_args[0][2], 1)

    def test_no_time_left_ends_run_before_bash(self):
        now = [0.0]

        def late(messages):
            now[0] = 300.0
            return tool_completion(("bash", {"command": "true"}), ("write", {"path": "w.txt", "content": "x"}))

        agent = self.agent([late], Limits(max_seconds=300), clock=lambda: now[0])
        with mock.patch("dllm.tools.run_command") as bash_run:
            res = agent.run("task")
        self.assertEqual((res.status, res.limit), ("limit_reached", "max_seconds"))
        bash_run.assert_not_called()
        self.assertFalse((self.workdir / "w.txt").exists())
        tool_msgs = [m["content"] for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        for text in tool_msgs:
            self.assertIn("time limit", text)

    def test_no_time_left_skips_check(self):
        now = [0.0]

        def late(messages):
            now[0] = 301.0
            return finish("partly done")

        with mock.patch("dllm.agent.run_command") as check_run:
            res = self.agent([late], Limits(max_seconds=300), clock=lambda: now[0],
                             check_command="make test").run("task")
        self.assertEqual((res.status, res.limit, res.summary), ("limit_reached", "max_seconds", "partly done"))
        check_run.assert_not_called()

    def test_check_cut_by_time_limit_is_limit_reached(self):
        now = [0.0]

        def late(messages):
            now[0] = 293.0
            return finish("partly done")

        def check_times_out(command, cwd, timeout, cancel_event, env=None):
            now[0] += timeout  # a timed-out check uses up its whole timeout
            return CommandResult(output="partial", returncode=-9, timed_out=True, cancelled=False)

        with mock.patch("dllm.agent.run_command", side_effect=check_times_out) as check_run:
            res = self.agent([late], Limits(max_seconds=300), clock=lambda: now[0],
                             check_command="make test").run("task")
        self.assertEqual(check_run.call_args[0][2], 7)  # clamped below check_timeout (300)
        self.assertEqual((res.status, res.limit, res.summary), ("limit_reached", "max_seconds", "partly done"))
        self.assertIn("[check timed out after 7s]", res.check.output_tail)

    def test_check_timing_out_at_its_own_timeout_is_a_failure(self):
        def check_times_out(command, cwd, timeout, cancel_event, env=None):
            return CommandResult(output="slow", returncode=-9, timed_out=True, cancelled=False)

        with mock.patch("dllm.agent.run_command", side_effect=check_times_out) as check_run:
            res = self.agent([finish(), finish(), finish()], Limits(max_seconds=1000), clock=lambda: 0.0,
                             check_command="make test").run("task")
        self.assertEqual(check_run.call_args[0][2], 300)
        self.assertEqual((res.status, res.check.attempts), ("check_failed", 3))

    def test_cancel_during_retry_wait_is_cancelled(self):
        requests = []

        def transport(url, headers, body, timeout):
            requests.append(url)
            return (429, {"Retry-After": "8"}, b'{"error": {"message": "slow down"}}')

        client = ChatClient(Profile("p", "http://h/v1", "K", "m"), "sk-agent-key-123", transport=transport,
                            max_retries=1)
        threading.Timer(0.3, self.cancel.set).start()
        started = time.monotonic()
        res = Agent(client, self.ctx, Limits()).run("task")
        self.assertLess(time.monotonic() - started, 5)  # not the 8 s Retry-After
        self.assertEqual((res.status, res.error, res.provider_error), ("cancelled", None, False))
        self.assertEqual(len(requests), 1)

    def test_model_call_stopped_by_deadline_is_limit_reached(self):
        def transport(url, headers, body, timeout):
            return (503, {}, b"busy")

        client = ChatClient(Profile("p", "http://h/v1", "K", "m"), "sk-agent-key-123", transport=transport,
                            sleep=lambda s: None, clock=lambda: 299.5)
        res = Agent(client, self.ctx, Limits(max_seconds=300), clock=lambda: 0.0).run("task")
        self.assertEqual((res.status, res.limit), ("limit_reached", "max_seconds"))
        self.assertIn("time limit reached", res.error)  # the last provider failure stays visible
        self.assertFalse(res.provider_error)

    def test_client_gets_the_cancel_event(self):
        agent = self.agent([finish()])
        agent.run("task")
        self.assertIs(self.client.cancels[0], self.cancel)

    def test_token_limit(self):
        script = [tool_completion(("write", {"path": "a", "content": "x"}), tokens=(1_500_000, 600_000))]
        res = self.agent(script).run("task")
        self.assertEqual(res.status, "limit_reached")
        self.assertEqual(res.limit, "max_tokens_total")
        self.assertEqual(res.input_tokens, 1_500_000)
        self.assertEqual(res.output_tokens, 600_000)

    def test_llm_error_ends_run(self):
        def boom(messages):
            raise LLMError("bad tools", 400)

        res = self.agent([boom]).run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("bad tools", res.error)
        # A 400 is a request the run built (bad tools, too long a context): not the provider's fault.
        self.assertEqual((res.provider_error, res.http_status), (False, 400))

    def test_provider_error_by_http_status(self):
        """Auth, no credits, missing model, request timeouts, rate limits, server errors and
        failures without a status are the provider's; other 4xx (400, 413, 422) are the run's own."""
        cases = {None: True, 302: True, 401: True, 402: True, 403: True, 404: True, 408: True, 429: True,
                 500: True, 503: True, 400: False, 413: False, 422: False}
        for status, provider in cases.items():
            def boom(messages, status=status):
                raise LLMError("failed", status)

            with self.subTest(status=status):
                res = self.agent([boom]).run("task")
                self.assertEqual((res.status, res.provider_error, res.http_status), ("error", provider, status))

    def test_only_provider_failures_set_provider_error(self):
        def unexpected(messages):
            raise AttributeError("'str' object has no attribute 'get'")

        res = self.agent([unexpected]).run("task")
        self.assertEqual((res.status, res.provider_error), ("error", False))
        res = self.agent([finish()]).run("task")
        self.assertEqual((res.status, res.provider_error), ("done", False))

    def test_unexpected_client_exception_ends_run(self):
        path = self.dir / "traj.json"

        def boom(messages):
            raise AttributeError("'str' object has no attribute 'get'")

        res = self.agent([boom], trajectory_path=path).run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("AttributeError", res.error)
        self.assertEqual(json.loads(path.read_text())["status"], "error")

    def test_on_step_exception_ends_run(self):
        def bad(n, label):
            raise RuntimeError("callback broke")

        res = self.agent([write("a.txt"), finish()], on_step=bad).run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("RuntimeError: callback broke", res.error)

    def test_trajectory_write_failure_does_not_break_run(self):
        blocker = self.dir / "file"
        blocker.write_text("x")
        res = self.agent([finish()], trajectory_path=blocker / "traj.json").run("task")
        self.assertEqual(res.status, "done")

    def test_cancel(self):
        def cancel_after(messages):
            self.cancel.set()
            return write("a.txt")

        res = self.agent([cancel_after, finish()]).run("task")
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(len(self.client.calls), 1)
        self.assertFalse((self.workdir / "a.txt").exists())

    def test_cancel_before_second_step(self):
        agent = self.agent([write("a.txt"), finish()])
        agent.on_step = lambda n, label: self.cancel.set()
        res = agent.run("task")
        self.assertEqual(res.status, "cancelled")
        self.assertEqual(len(self.client.calls), 1)

    def test_check_pass(self):
        res = self.agent([write("a.txt"), finish()], check_command="test -f a.txt").run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.check.exit_code, 0)
        self.assertEqual(res.check.attempts, 1)

    def test_check_fail_then_fix(self):
        script = [finish(), write("a.txt"), finish()]
        res = self.agent(script, check_command="test -f a.txt").run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.check.attempts, 2)
        self.assertIn("check failed", self.client.calls[1][-1]["content"])

    def test_check_output_tail_in_message(self):
        script = [finish(), finish(), finish()]
        self.agent(script, check_command="echo boom-marker; exit 3").run("task")
        self.assertIn("boom-marker", self.client.calls[1][-1]["content"])

    def test_check_fail_three_times(self):
        res = self.agent([finish(), finish(), finish()], check_command="exit 1").run("task")
        self.assertEqual(res.status, "check_failed")
        self.assertEqual(res.check.attempts, 3)
        self.assertEqual(res.check.exit_code, 1)

    def test_check_runs_with_scrubbed_env(self):
        base = dict(os.environ, FOO_API_KEY="secret")
        self.ctx.env = scrubbed_env(["FOO_API_KEY"], base)
        script = [finish(), finish(), finish()]
        self.agent(script, check_command="echo [$FOO_API_KEY]; exit 1").run("task")
        msg = self.client.calls[1][-1]["content"]
        self.assertIn("[]", msg)
        self.assertNotIn("secret", msg)

    def test_check_spawn_error_ends_run(self):
        with mock.patch("dllm.agent.run_command", side_effect=OSError("no shell")):
            res = self.agent([finish()], check_command="true").run("task")
        self.assertEqual(res.status, "error")
        self.assertIn("no shell", res.error)

    def test_calls_after_finish_not_run(self):
        c = tool_completion(("finish", {"summary": "s"}), ("write", {"path": "b.txt", "content": "x"}))
        agent = self.agent([c])
        res = agent.run("task")
        self.assertEqual(res.status, "done")
        self.assertFalse((self.workdir / "b.txt").exists())
        tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertIn("not run", tool_msgs[1]["content"])

    def test_finish_after_failed_call_in_same_response_not_run(self):
        c = tool_completion(("edit", {"path": "missing.py", "edits": [{"old_text": "a", "new_text": "b"}]}),
                            ("finish", {"summary": "edited missing.py"}),
                            ("write", {"path": "b.txt", "content": "x"}))
        agent = self.agent([c, finish("fixed it")])
        res = agent.run("task")
        self.assertEqual((res.status, res.steps), ("done", 2))
        self.assertTrue(res.summary.startswith("fixed it"))
        self.assertIn("edit or write that failed: missing.py", res.summary)  # never redone
        self.assertFalse((self.workdir / "b.txt").exists())  # calls after a refused finish still skip
        msgs = [m["content"] for m in self.client.calls[1] if m["role"] == "tool"]
        self.assertTrue(msgs[0].startswith("Error:"))
        self.assertIn("finish was not run", msgs[1])
        self.assertIn("came after a finish that was refused", msgs[2])

    def test_finish_after_malformed_write_in_same_response_not_run(self):
        c = tool_completion(("write", "{not json"), ("finish", {"summary": "s"}))
        res = self.agent([c, finish("fixed")]).run("task")
        self.assertEqual((res.status, res.summary, res.steps), ("done", "fixed", 2))
        msgs = [m["content"] for m in self.client.calls[1] if m["role"] == "tool"]
        self.assertIn("finish was not run", msgs[1])

    def test_finish_after_malformed_read_still_runs(self):
        c = tool_completion(("read", "{not json"), ("finish", {"summary": "s"}))
        res = self.agent([c]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 1))

    def test_failed_edit_retried_in_same_response_does_not_block_finish(self):
        (self.workdir / "a.txt").write_text("one\n")
        c = tool_completion(("edit", {"path": "a.txt", "edits": [{"old_text": "on ", "new_text": "two"}]}),
                            ("edit", {"path": "./a.txt", "edits": [{"old_text": "one", "new_text": "two"}]}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c]).run("task")
        self.assertEqual((res.status, res.steps, res.summary), ("done", 1, "s"))
        self.assertEqual((self.workdir / "a.txt").read_text(), "two\n")

    def test_finish_after_unknown_tool_in_same_response_not_run(self):
        c = tool_completion(("str_replace", {"path": "a.txt"}), ("finish", {"summary": "s"}))
        res = self.agent([c, finish("ok")]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 2))

    def test_successful_write_to_path_starting_with_error_does_not_block_finish(self):
        (self.workdir / "Error: log.txt").write_text("x\n")  # a successful edit echoes the path first
        c = tool_completion(("edit", {"path": "Error: log.txt", "edits": [{"old_text": "x", "new_text": "y"}]}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c, finish("again")]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 1))

    def test_summary_notes_failed_edit_never_redone(self):
        bad = ("edit", {"path": "x.py", "edits": [{"old_text": "a", "new_text": "b"}]})
        res = self.agent([tool_completion(bad), finish("changed x.py")]).run("task")
        self.assertEqual(res.status, "done")
        self.assertIn("changed x.py", res.summary)
        self.assertIn("x.py", res.summary.split("changed x.py", 1)[1])  # the harness note names it
        self.assertIn("lack the change of an edit or write that failed", res.summary)

    def test_other_edit_to_same_file_does_not_clear_a_failed_edit(self):
        (self.workdir / "a.txt").write_text("one\ntwo\n")
        c = tool_completion(("edit", {"path": "a.txt", "edits": [{"old_text": "nope", "new_text": "NEW"}]}),
                            ("edit", {"path": "a.txt", "edits": [{"old_text": "two", "new_text": "three"}]}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c, finish("again")]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 2))  # the first finish was refused
        self.assertIn("edit or write that failed: a.txt", res.summary)

    def test_relative_path_redo_clears_an_absolute_failure(self):
        (self.workdir / "a.txt").write_text("one\n")
        c = tool_completion(("edit", {"path": str(self.workdir / "a.txt"),
                                      "edits": [{"old_text": "onee", "new_text": "uno"}]}),
                            ("edit", {"path": "a.txt", "edits": [{"old_text": "one", "new_text": "uno"}]}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c]).run("task")
        self.assertEqual((res.status, res.steps, res.summary), ("done", 1, "s"))

    def test_bash_redo_leaves_no_note(self):
        (self.workdir / "b.txt").write_text("b\n")
        miss = ("edit", {"path": "b.txt", "edits": [{"old_text": "nope", "new_text": "B"}]})
        res = self.agent([tool_completion(miss), tool_completion(("bash", {"command": "printf 'B\\n' > b.txt"})), finish("by bash")]).run("task")
        self.assertEqual((res.status, res.summary), ("done", "by bash"))

    def test_failed_edit_on_an_unchanged_file_never_counts_as_landed(self):
        # A repeat of an edit that already landed, a deletion whose old_text never matched, and a
        # typo whose new_text happens to be in the file all leave the file as it was at the failure.
        (self.workdir / "a.txt").write_text("one\n")
        (self.workdir / "d.py").write_text("a = 1\nold_block()\npass\n")
        edit = ("edit", {"path": "a.txt", "edits": [{"old_text": "one", "new_text": "uno"}]})
        cases = [(edit, edit),
                 (("edit", {"path": "d.py", "edits": [{"old_text": "old_blok()\n", "new_text": ""}]}),),
                 (("edit", {"path": "d.py", "edits": [{"old_text": "paas", "new_text": "pass"}]}),)]
        for calls in cases:
            with self.subTest(calls=calls[-1][1]["path"]):
                res = self.agent([tool_completion(*calls, ("finish", {"summary": "s"})), finish("again")]).run("task")
                self.assertEqual((res.status, res.steps), ("done", 2))
                self.assertIn(calls[-1][1]["path"], res.summary)
        self.assertEqual((self.workdir / "d.py").read_text(), "a = 1\nold_block()\npass\n")

    def test_landed_reads_only_what_the_file_tools_read(self):
        wd = self.workdir
        (wd / "w.txt").write_bytes(b"x\r\n")
        (wd / "b.bin").write_bytes(b"\xff\xfe")
        os.mkfifo(str(wd / "fifo"))
        cases = [("write", {"path": "w.txt", "content": "x\n"}, True),
                 ("write", {"path": "w.txt", "content": "y"}, False),
                 ("edit", {"path": "b.bin", "edits": [{"old_text": "a", "new_text": "b"}]}, False),
                 ("write", {"path": "../outside", "content": ""}, False),
                 ("write", {"path": "fifo", "content": "x"}, False),
                 ("write", {"path": "a\x00b", "content": "x"}, False),
                 ("write", {"path": "\ud800", "content": "x"}, False)]
        for name, args, want in cases:
            with self.subTest(path=args["path"]):
                done = []
                t = threading.Thread(target=lambda: done.append(agent_mod._landed(wd, name, args, None)),
                                     daemon=True)
                t.start()
                t.join(5)
                self.assertEqual(done, [want])
        (wd / "big.txt").write_text("abc")
        with mock.patch("dllm.tools.MAX_FILE_BYTES", 2):
            self.assertFalse(agent_mod._landed(wd, "write", {"path": "big.txt", "content": "abc"}, None))

    def test_failed_edit_with_unusable_path_ends_the_run_normally(self):
        os.mkfifo(str(self.workdir / "fifo"))
        for path in ("a\x00b", "\ud800", "fifo"):
            with self.subTest(path=path):
                c = tool_completion(("edit", {"path": path, "edits": [{"old_text": "x", "new_text": "y"}]}),
                                    ("finish", {"summary": "s"}))
                done = []
                t = threading.Thread(target=lambda: done.append(self.agent([c, finish("again")]).run("task")),
                                     daemon=True)
                t.start()
                t.join(10)
                self.assertEqual(len(done), 1, "run hung")
                self.assertEqual((done[0].status, done[0].steps), ("done", 2))

    def test_unknown_tool_with_invalid_json_blocks_finish(self):
        c = tool_completion(("edti", "{not json"), ("finish", {"summary": "s"}))
        res = self.agent([c, finish("again")]).run("task")
        self.assertEqual((res.status, res.steps, res.summary), ("done", 2, "again"))

    def test_edit_without_path_blocks_finish_but_adds_no_note(self):
        c = tool_completion(("edit", {"edits": [{"old_text": "a", "new_text": "b"}]}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c, finish("again")]).run("task")
        self.assertEqual((res.status, res.steps, res.summary), ("done", 2, "again"))

    def test_summary_has_no_note_when_failed_edit_was_redone(self):
        bad = ("edit", {"path": "x.py", "edits": [{"old_text": "a", "new_text": "b"}]})
        res = self.agent([tool_completion(bad), write("x.py", "b"), finish("made x.py")]).run("task")
        self.assertEqual(res.summary, "made x.py")

    def test_finish_after_failed_read_still_runs(self):
        # Only a failed edit or write means the summary could claim work that did not happen.
        c = tool_completion(("read", {"path": "missing.py"}), ("write", {"path": "a.txt", "content": "x"}),
                            ("finish", {"summary": "s"}))
        res = self.agent([c]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 1))

    def test_finish_after_failed_bash_command_still_runs(self):
        # A nonzero exit is output, not a tool error: the check command is what judges the work.
        c = tool_completion(("bash", {"command": "false"}), ("finish", {"summary": "s"}))
        res = self.agent([c]).run("task")
        self.assertEqual((res.status, res.steps), ("done", 1))

    def test_trajectory_written_each_step(self):
        path = self.dir / "out" / "traj.json"
        seen = []

        def peek(messages):
            seen.append(path.exists())
            return finish()

        res = self.agent([write("a.txt"), peek], trajectory_path=path).run("task")
        self.assertEqual(seen, [True])
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "done")
        self.assertIn("messages", data)
        self.assertEqual(set(data["stats"]), {"steps", "seconds", "input_tokens", "output_tokens"})
        self.assertEqual(data["stats"]["steps"], res.steps)
        self.assertNotIn("\n", path.read_text())  # compact JSON, not indented
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_on_step_progress(self):
        seen = []
        self.agent([write("a.txt"), finish()], on_step=lambda n, label: seen.append((n, label))).run("task")
        self.assertEqual(seen[0], (1, "write: a.txt"))
        self.assertEqual(seen[1][0], 2)

    def test_first_messages(self):
        self.agent([finish()]).run("do the thing")
        first = self.client.calls[0]
        self.assertEqual(first[0], {"role": "system", "content": SYSTEM_PROMPT})
        self.assertEqual(first[1], {"role": "user", "content": "do the thing"})
        self.assertEqual(len(first), 2)


SECRET = "sk-test-secret-123456"
# Prints SECRET without the command text containing it, so assistant messages stay clean.
PRINT_SECRET = "printf 'sk-test-%s\\n' 'secret-123456'"


def emit_secret(before, after):
    """A command printing before + SECRET + after (Python expressions) whose text holds no piece of SECRET."""
    return ("python3 -c \"import binascii,sys; k=binascii.unhexlify('%s').decode(); "
            "sys.stdout.write(%s + k + %s)\"" % (SECRET.encode().hex(), before, after))


class RedactTest(unittest.TestCase):
    setUp = AgentTest.setUp
    agent = AgentTest.agent

    def test_redacts_tool_output_summary_and_trajectory(self):
        path = self.dir / "traj.json"
        script = [
            tool_completion(("bash", {"command": PRINT_SECRET})),
            tool_completion(("read", {"path": "creds.txt"})),
            finish("found " + SECRET),
        ]
        (self.workdir / "creds.txt").write_text("KEY=%s\n" % SECRET)
        res = self.agent(script, trajectory_path=path, redact=[SECRET]).run("task")
        self.assertEqual(res.status, "done")
        bash_out = self.client.calls[1][-1]["content"]
        read_out = self.client.calls[2][-1]["content"]
        self.assertIn("***", bash_out)
        self.assertIn("KEY=***", read_out)
        self.assertEqual(res.summary, "found ***")
        traj = path.read_text()
        self.assertIn("***", traj)
        for text in (bash_out, read_out, traj, repr(res)):
            self.assertNotIn(SECRET, text)

    def test_redacts_check_output(self):
        path = self.dir / "traj.json"
        res = self.agent([finish()], trajectory_path=path, redact=[SECRET], max_check_failures=1,
                         check_command=PRINT_SECRET + "; exit 1").run("task")
        self.assertEqual(res.status, "check_failed")
        self.assertIn("***", res.check.output_tail)
        self.assertNotIn(SECRET, res.check.output_tail)
        traj = path.read_text()
        self.assertIn("***", traj)  # the failed-check tool message
        self.assertNotIn(SECRET, traj)

    def test_redacts_passing_check_output(self):
        res = self.agent([finish()], redact=[SECRET], check_command=PRINT_SECRET).run("task")
        self.assertEqual(res.status, "done")
        self.assertEqual(res.check.output_tail.strip(), "***")

    def test_redacts_task_message(self):
        self.agent([finish()], redact=[SECRET]).run("file says " + SECRET)
        self.assertEqual(self.client.calls[0][1]["content"], "file says ***")

    def test_redacts_progress_label_and_stored_assistant_message(self):
        seen = []
        script = [tool_completion(("bash", {"command": "echo " + SECRET})), finish()]
        self.agent(script, redact=[SECRET], on_step=lambda n, label: seen.append(label)).run("task")
        self.assertEqual(seen[0], "bash: echo ***")
        stored = self.client.calls[1][2]["tool_calls"][0]["function"]["arguments"]
        self.assertNotIn(SECRET, stored)
        self.assertIn("exit code: 0\n***", self.client.calls[1][-1]["content"])  # ran the raw command

    def assert_no_fragment(self, *texts):
        pieces = {SECRET[i:i + 8] for i in range(len(SECRET) - 7)}
        for text in texts:
            for piece in pieces:
                self.assertNotIn(piece, text)

    def test_no_key_fragment_at_shell_head_cut(self):
        path = self.dir / "traj.json"
        script = [tool_completion(("bash", {"command": emit_secret("'x'*4990", "'y'*20000")})), finish()]
        self.agent(script, trajectory_path=path, redact=[SECRET]).run("task")
        out = self.client.calls[1][-1]["content"]
        self.assertIn("characters cut", out)
        self.assertIn("x***\n... [", out)
        self.assert_no_fragment(out, path.read_text())

    def test_no_key_fragment_at_shell_tail_cut(self):
        path = self.dir / "traj.json"
        script = [tool_completion(("bash", {"command": emit_secret("'y'*20000", "'z'*4990")})), finish()]
        self.agent(script, trajectory_path=path, redact=[SECRET]).run("task")
        out = self.client.calls[1][-1]["content"]
        self.assertIn("cut] ...\n***z", out)
        self.assert_no_fragment(out, path.read_text())

    def test_no_key_fragment_at_read_line_cut(self):
        path = self.dir / "traj.json"
        (self.workdir / "long.txt").write_text("x" * 1990 + SECRET + "y" * 100 + "\n")
        script = [tool_completion(("read", {"path": "long.txt"})), finish()]
        self.agent(script, trajectory_path=path, redact=[SECRET]).run("task")
        out = self.client.calls[1][-1]["content"]
        self.assertIn("x***... [line cut]", out)
        self.assert_no_fragment(out, path.read_text())

    def test_progress_label_redacted_before_cut(self):
        seen = []
        script = [tool_completion(("bash", {"command": "echo " + "x" * 65 + SECRET})), finish()]
        self.agent(script, redact=[SECRET], on_step=lambda n, label: seen.append(label)).run("task")
        self.assertEqual(seen[0], "bash: echo " + "x" * 65 + "***")
        self.assert_no_fragment(*seen)

    def test_short_redact_values_ignored(self):
        script = [tool_completion(("bash", {"command": "echo short-ok"})), finish()]
        self.agent(script, redact=["short", "", "ok"]).run("task")
        self.assertIn("short-ok", self.client.calls[1][-1]["content"])


if __name__ == "__main__":
    unittest.main()
