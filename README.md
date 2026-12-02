# dllm-subagents

A plugin for Claude Code and Codex that lets the main agent hand build and edit jobs to a fast-model coding subagent (Mercury, or gpt-oss-120b on Cerebras, Groq, or OpenRouter). The orchestrator keeps the design work; the fast model types the code.

## What it is and how it works

The plugin has two parts: a stdlib-only Python MCP server that exposes four tools (`fast_agent`, `fast_agent_wait`, `fast_agent_cancel`, `fast_agent_undo`), and a skill, `delegate-fast`, that teaches the host when and how to use them.

Each run is a loop where the subagent can `read`, `write`, `edit`, run `bash`, and `finish`. When it finishes, the harness (not the subagent) computes the git diff of what changed and runs your `check_command` if you gave one, then returns the status, diff, and check result to the orchestrator. Every run takes a snapshot first, so `fast_agent_undo` can revert it.

## Install in Claude Code

```
/plugin marketplace add camkeith/dllm-subagents
/plugin install dllm-subagents@dllm-subagents
```

For local development:

```
claude --plugin-dir <repo>/plugins/dllm-subagents
```

## Install in Codex

Verified locally with Codex CLI 0.164 from a local path:

```
codex plugin marketplace add camkeith/dllm-subagents
codex plugin add dllm-subagents@dllm-subagents
```

Codex copies the plugin into `~/.codex/plugins/cache/`. To pick up updates, run `codex plugin marketplace upgrade` and reinstall.

Codex uses `.codex-plugin/plugin.json` and `codex.mcp.json` instead of `.mcp.json` because it does not expand `${CLAUDE_PLUGIN_ROOT}` in `.mcp.json`; `codex.mcp.json` uses a path relative to the plugin.

## Requirements

- Python 3.9 or newer, available as `python3` on PATH.
- git 2.31 or newer (snapshots set filter drivers through `GIT_CONFIG_COUNT`).
- macOS or Linux.

## API keys

Provide the key for your provider either as an environment variable or in `~/.config/dllm-subagents/keys.env`, one `NAME=value` per line:

```
INCEPTION_API_KEY=...
CEREBRAS_API_KEY=...
```

```
chmod 600 ~/.config/dllm-subagents/keys.env
```

Codex forwards only the four provider variables listed in `codex.mcp.json` (`INCEPTION_API_KEY`, `CEREBRAS_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`), so the keys file is the reliable option there. Keys are removed from the subagent's shell environment and redacted from tool output, logs, and results.

## Providers

| Name | Base URL | Key env var | Model |
| --- | --- | --- | --- |
| `mercury` (default) | `https://api.inceptionlabs.ai/v1` | `INCEPTION_API_KEY` | `mercury-3` |
| `cerebras` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | `gpt-oss-120b` |
| `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | `openai/gpt-oss-120b:nitro` |

Model IDs as shipped; live verification pending (see Speed and live results).

**Mercury shutdown:** Inception's Mercury API stops after December 28, 2026. Change `default_provider` in `~/.config/dllm-subagents/config.json` before then.

Example `~/.config/dllm-subagents/config.json`:

```json
{
  "default_provider": "cerebras",
  "limits": {"max_steps": 60, "max_seconds": 600},
  "providers": {
    "local": {
      "base_url": "http://localhost:8000/v1",
      "api_key_env": "LOCAL_API_KEY",
      "model": "my-local-model",
      "max_tokens_field": "max_tokens"
    }
  }
}
```

Any OpenAI-compatible chat completions endpoint works (a local vLLM or Ollama, for example). Use it with `provider: "local"` or by setting it as `default_provider`.

Give a `base_url` you add an `https://` address unless it is on your own machine. The key travels in the `Authorization` header. Redirects are not followed, so the key is never sent on to another address: a provider that redirects gets an error naming the new host, and you set `base_url` to the final address.

The Cerebras free trial (5 requests per minute on gpt-oss-120b) is too slow for an agent loop; use pay-as-you-go.

## Limits

Defaults: 40 steps, 300 seconds, 2,000,000 tokens per run. Change them under `limits` in `config.json`, or per call with `max_steps` (1 to 150) and `max_seconds` (10 to 1800).

Each `fast_agent` and `fast_agent_wait` call returns within 50 seconds by default, with `status: running` if the run is still going; the orchestrator then calls `fast_agent_wait` again. Set `wait_seconds` in `config.json` to change it, up to 55. The cap exists because Codex's default tool timeout is 60 seconds.

## Safety and guardrails

The subagent's `bash` runs as you, in your repo, outside the permission prompts of Claude Code or Codex. Guardrails block common accidents. A `bash` command is refused when it has:

- a git command that is not read-only (only `status`, `diff`, `log`, `show`, `ls-files`, `grep`, `blame`, and `rev-parse` are allowed, so `git add`, `git commit`, `git stash` and the rest are blocked)
- `sudo` or `doas`
- a recursive `rm` of a path outside the repo or of the repo itself, after a `cd` the guard cannot follow, or on a target that uses a variable or command substitution (such as `rm -rf $DIR/*`)
- `curl` or `wget` piped into a shell, or a shell reading a download (`bash <(curl ...)`)
- `mkfs`, or `dd` writing to a device under `/dev`
- `shutdown`, `reboot`, `poweroff`, or `halt`
- `keys.env`, or the full path of the plugin's config directory, anywhere in it (a `~/...` spelling of that path is not caught)

The subagent's `bash` and the check command get your environment minus anything that looks secret. The provider key variables are always removed. So are variables whose names match, ignoring case, `*_API_KEY`, `*_APIKEY`, `*_KEY`, `*_TOKEN`, `*_SECRET`, `*_SECRET_*`, `*SECRET_KEY*`, `*PASSWORD*`, `*_PASS`, `*_PWD`, `*PASSPHRASE*`, `*CREDENTIAL*`, `*_DSN`, `*_PAT`, `*_AUTH`, `AWS_*` (except `AWS_REGION`, `AWS_DEFAULT_REGION` and `AWS_PROFILE`), `ANTHROPIC_*`, `OPENAI_*`, `GITHUB_TOKEN`, `GH_TOKEN` or `SSH_AUTH_SOCK`, plus `CDPATH`, `ENV` and `BASH_ENV`, and any variable whose value is a URL with a password in it (`scheme://user:password@host`, as in many `DATABASE_URL`s). `PATH`, `HOME`, `USER`, `SHELL`, `LANG`, `LC_*`, `TERM`, `TMPDIR` and `PWD` are always kept. If a build or test command needs one of the removed variables (an `NPM_TOKEN` for a private registry, for example), list it in `config.json` as `"pass_env": ["NPM_TOKEN"]`. Provider keys are removed even when listed there.

These are **not a security boundary.** The subagent has network access and can read files outside the repo through bash, and a deliberately encoded read (base64, for example) can get around key redaction. Do not point it at untrusted repos. The file tools (`read`, `write`, `edit`) are confined to the repo, and `write` and `edit` refuse paths inside a `.git` directory.

## Snapshots and undo

- The repo must be a git repo (`git init` if it is not).
- Snapshots never touch your index, HEAD, refs, or stash.
- While a run is active, do not edit files anywhere in its repository, in your own editor or otherwise. Snapshots and undo cover the whole repo, even when `workdir` is a subdirectory, so your edits would show up in the run's diff and `fast_agent_undo` would revert them.
- Files ignored by git before the run are never deleted by undo, and changes the run makes to them are not tracked.
- Edits inside nested git repositories (an untracked directory with its own `.git`) or inside submodules are not tracked: they are not in the diff, and undo does not revert them. The result names any nested repository it left out.
- Files marked skip-worktree, including files outside a sparse checkout, are snapshotted as the index has them, so edits the run makes to them are not tracked.
- Undo is all or nothing: if applying the revert fails partway, the files it touched are put back as they were.
- With `core.autocrlf` or a `text=auto` attribute, undo restores each file's content, but its line endings follow git's normalization, not necessarily what was on disk before the run.
- Make sure dependency and build directories (`node_modules`, `.venv`, `dist`, `build`) are git-ignored, especially in a fresh `git init` repo. A run that creates huge numbers of files git does not ignore makes snapshots slow, and the result then lists only 100 files plus a `git diff --stat` command for the rest.
- One active run per repo or worktree, enforced across sessions.
- Run records and logs live in `$DLLM_SUBAGENTS_RUNS_DIR` when it is set, else in the plugin data directory, or `~/.cache/dllm-subagents/runs` when there is none.

## Speed and live results

### Live eval suite

`scripts/evals.py` runs realistic delegation jobs against a provider. Each job is a small starter repo, a brief like the orchestrator would write, the check command the model is given, and a hidden check it never sees (so a model cannot pass by writing weak tests). Offline tests (`tests/test_evals.py`) prove every hidden check fails on the starter repo and passes on a reference solution.

```
python3 scripts/evals.py --provider mercury --repeat 2      # all jobs, 2 runs each
python3 scripts/evals.py --case write_tests --keep          # one job, keep the repo and trajectory
python3 scripts/evals.py --out results.json                 # also write every run as JSON (after each run)
```

A run passes when the agent finishes with status `done` and the hidden check passes. The hidden tests never touch the repo: `scripts/evals.py` sends their sources, and the ids of the tests they define, to `scripts/eval_hidden_runner.py` on stdin, and the runner loads them from memory. The harness starts the runner with its own interpreter (an absolute path, not a `python3` looked up on the `PATH` the model could change), with `-I -S`, a fresh, empty bytecode cache and the repo last on `sys.path`. The runner writes a per-run nonce to a private copy of its stdout, and exits at once, only when all of these hold:

- Every expected hidden test, and every other test it loaded (at least one), counted a success in the runner's own result class, with no failure, error or skip. A skip anywhere in the graded suite fails the case, in a test the model wrote too: that is deliberate, since raising `SkipTest` from model code is an easy way to fake a pass.
- The suite was built from objects bound before any model code ran: the hidden modules the runner made (not whatever `sys.modules` holds later), the stdlib `TestSuite` class, its loader, and its checker with every builtin the checker uses.
- Compared before and after the run, no function, class or other descriptor in `unittest`'s modules and classes, in `builtins` or in the hidden test classes was replaced, added or removed, and no function there got different code or defaults. A change undone before the run ends is not seen. Plain settings such as `TestCase.maxDiff = None`, and the hidden modules' other functions and data, are not compared.
- Repo modules were imported from `.py` source only (a path hook), so neither a `.pyc` outside `__pycache__` nor an extension module stood in for one, also through a symlinked directory.

The processes that run the model's own tests (in `write_tests` and the tests guard) start the same way: `-I -S`, a fresh bytecode cache, source-only imports and the repo last on `sys.path`. The runner's output is capped (64 MiB per file, and only the ends are read back) and its process group is always killed, even on Ctrl-C.

This stops accidental and naive passes: early exits, skips, a swapped or narrowed hidden module, patched `unittest` or builtins (code swapped into an existing function included), planted or sourceless bytecode, a shimmed interpreter, and a redirected or buried nonce. It does not stop model code written to beat the runner. That code runs inside the grader process, so it can, for example, read the nonce from the runner's frames; and a model with unrestricted bash can also leave a detached process running during the check, edit the harness files, or plant modules in a writable stdlib directory. Real isolation, an open P1 item in `TODOS.md`, would stop those.

The per-case and per-category summaries count provider failures in an `errors` column and leave them out of the pass rate: rate is passes / (runs - errors), shown as `-` when every run hit a provider error. A provider failure is a model call that failed for good with no HTTP status (such as a network error or an unreadable reply), a redirect, a 401, 402 (out of credits), 403, 404 or 408, a 429 rate limit, or a 5xx server error. Any other 4xx (400, 413, 422) rejects a request the run built, such as one with too long a context, so it counts as a failed run, as does a run the model itself ended in status `error` (such as three replies in a row without a valid tool call). Each row in `--out` records this as `provider_error`, with the status in `http_status`. A provider failure the client was still retrying when the run's time ran out ends the run as `limit_reached`, which counts as a failed run.

The hidden checks are hidden, not secret. The agent and the hidden check run with `HOME` and `TMPDIR` pointing at a throwaway directory inside the run's temp dir, so the real home and other kept runs are not the obvious place to look, but the model's `bash` is not sandboxed: it can still find `scripts/eval_cases.py` (or a kept run) and read the checks. The scores measure models that do the job, not ones that hunt for the grader.

| Job | What it asks for | Hidden check |
| --- | --- | --- |
| `spec_module` | Build `slugify` from a written spec, with tests | Spec tests, edge cases included |
| `follow_pattern` | Add an orders handler following the users handler | Behaviour per the brief, routes registered |
| `rename_across_files` | Rename a function and keyword across a small package (10 files change), keep a deprecated alias | No old names left, alias warns and forwards, behaviour kept |
| `write_tests` | Write tests for existing money parsing code | Tests pass on the original and fail on 3 planted bugs |
| `fix_failing_test` | Make a failing test pass without editing tests | Every file under `tests/` untouched, extra tests pass |
| `large_file_edit` | Change one function in a 600-line file | New behaviour, every other function unchanged |
| `add_types_docs` | Add type hints and docstrings | Every public function annotated, behaviour unchanged |
| `debug_symptom` | Find a bug from a symptom report only | A test reproducing the symptom |

### Results

Mercury (`mercury-3`), 2026-11-16, 2 runs per job: 16 of 16 runs passed the hidden checks. For jobs whose brief asks for tests, the hidden check also requires the model's new tests to fail against the original or a stub implementation, so a run that skips the tests or writes weak ones does not pass. Runs took 4 to 11 steps and 2 to 12 seconds; the rename took 9 and 11 steps. In `debug_symptom` both runs fixed the root cause (a shared cache mutated on every call) and added a regression test, but that is one small case; the skill still advises against delegating subtle debugging.

Prompt change, measured in one 16-run comparison per prompt (per-job variance is high): telling the model that bash already starts in the working directory and to batch independent calls in one response took the suite from 125 to 104 steps, from 543k to 423k input tokens and from 127 s to 99 s, with the same pass rate. A later 16-run pass with the stricter checks took 99 steps, 419k input tokens and 102 s.

Cerebras, Groq and OpenRouter are not measured yet. The speed check (delegated job against the orchestrator alone) is still to do.

## Troubleshooting

- **"No API key for provider ..."**: the server looks for the provider's key variable in the environment, then in `~/.config/dllm-subagents/keys.env`. Set it in one of those places.
- **"A fast_agent run from another session is active"**: only one run per repo or worktree is allowed. Wait for it, cancel it, or use a separate git worktree.
- **A run record stuck as `running` after a crash** cannot be undone, because the run never finished and its changes were not recorded as complete.
- **Codex server does not start**: reinstall the plugin (`codex plugin add dllm-subagents@dllm-subagents`) and check `codex mcp list`.

## License

MIT. See `LICENSE`. Ported code from mini-swe-agent and Pi is credited in `THIRD_PARTY_NOTICES`.
