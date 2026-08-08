# PR Review Agent

A LangChain-based agent that reviews GitHub pull requests using Claude and the
[GitHub MCP server](https://github.com/github/github-mcp-server): it fetches
the diff, posts inline comments on specific issues, and submits a top-level
review with a verdict (APPROVE / REQUEST_CHANGES / COMMENT).

## How it works

- `agent.py` builds a LangChain `AgentExecutor` (tool-calling agent, Claude
  as the model) and runs it against one PR at a time.
- `tools/github_tools.py` connects to the GitHub MCP server and exposes six
  LangChain tools: `get_pr_diff`, `get_pr_metadata`, `get_pr_files`,
  `post_review_comment`, `post_pr_review`, `check_ci_status`.
- `tools/diff_parser.py` parses the unified diff into per-file hunks and
  filters out lockfiles/generated/vendored files and whitespace-only diffs
  (used for the pre-run file count, not to restrict what the model can see).
- `prompts/review_prompt.py` holds the system prompt the agent follows.
- The agent prints a JSON summary to stdout at the end
  (`files_reviewed`, `issues_by_severity`, `verdict`, the full list of
  comments posted) built from the actual tool calls made, not from the
  model's free-text answer -- so it stays accurate even if the model's final
  message is chatty or malformed.

## Setup

### 1. Create tokens

- **Anthropic API key**: [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys)
- **GitHub token**: a fine-grained PAT scoped to the target repo(s) with
  "Pull requests: Read and write" and "Contents: Read", or a classic PAT with
  the `repo` and `read:user` scopes.

### 2. Configure environment

```bash
cp .env.example .env
# edit .env and fill in ANTHROPIC_API_KEY and GITHUB_PERSONAL_ACCESS_TOKEN
```

### 3. Install dependencies

Requires **Python 3.11 or 3.12** (matches the sandbox image). The pinned
`langchain==0.3.27` line does not yet support Python 3.14 -- it fails at
import time there with a `typing`/forward-ref error unrelated to this
project's code. If your default `python3` is 3.13+, create the venv with an
explicit interpreter, e.g. `uv venv --python 3.12 .venv` or `python3.12 -m venv .venv`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running locally

```bash
python agent.py --repo owner/name --pr 42
```

Optional: point at a different config file (default is `config/agent.yaml`):

```bash
python agent.py --repo owner/name --pr 42 --config config/agent.yaml
```

The agent prints its tool-call trace (`verbose=True`) to stderr/stdout as it
works, followed by a final JSON summary block.

### Testing via OpenRouter or Nebius instead of Anthropic directly

Both OpenRouter and Nebius AI Studio (Token Factory) are OpenAI-wire-compatible
gateways, not the native Anthropic Messages API, so either path goes through
`langchain-openai`'s `ChatOpenAI` pointed at that provider's `base_url` rather
than `ChatAnthropic` (see `build_llm()` in `agent.py`). `effort` from
`config/agent.yaml` is not forwarded on either path -- it's an Anthropic-native
request extension with no equivalent there.

**OpenRouter:** set `OPENROUTER_API_KEY` in `.env` (get one at
[openrouter.ai/settings/keys](https://openrouter.ai/settings/keys)). Defaults
to `anthropic/claude-opus-5` -- override with `OPENROUTER_MODEL`. Heads up:
OpenRouter's *free-tier* model catalog changes week to week and includes
non-chat models (embeddings) mixed in with chat models -- verify a model slug
against `https://openrouter.ai/api/v1/models` (filter for `"tools"` in
`supported_parameters` and `pricing.prompt == "0"`) before using it; a stale
or wrong slug fails at request time, not at startup.

**Nebius AI Studio:** set `NEBIUS_API_KEY` in `.env` (get one at
[studio.nebius.com](https://studio.nebius.com/)). Defaults to
`MiniMaxAI/MiniMax-M3` -- override with `NEBIUS_MODEL`.

**Precedence when more than one key is set:** `NEBIUS_API_KEY` >
`OPENROUTER_API_KEY` > `ANTHROPIC_API_KEY`.

**Model choice matters here more than it looks.** This agent runs a 6-tool,
multi-step agentic loop (fetch diff → fetch metadata → fetch files → check
CI → post N inline comments → submit review) inside a single
`AgentExecutor` run with `max_iterations=6`. Small/free models are
noticeably less reliable at this: in testing, a small free OpenRouter model
stopped after finding one real issue and posting one comment, then produced
a final answer without ever calling `post_pr_review` -- no error, it just
treated the review as "done" early. If a run finishes with `verdict: null` in
the JSON summary, that's very likely what happened; a stronger model or
raising `max_iterations` (in `agent.py:run_review`) are the two levers.

## Running in the sandbox (Docker)

```bash
docker build -t pr-review-agent -f sandbox/Dockerfile .
docker run --rm --env-file .env pr-review-agent --repo owner/name --pr 42
```

The Dockerfile runs as a non-root user and installs only what's in
`requirements.txt`. Network egress is not restricted by the image itself
(Docker's default bridge network has no host allowlisting) -- if you need to
enforce the `api.anthropic.com` / `api.githubcopilot.com` allowlist from
`config/agent.yaml`, do it at your deployment's network layer (egress proxy,
firewall rules, container platform network policy).

## Running automatically on every PR

`.github/workflows/pr-review.yml` builds the sandbox image and runs it on
`pull_request: [opened, synchronize]`. It needs two repository secrets:

- `ANTHROPIC_API_KEY`
- `PR_AGENT_GITHUB_TOKEN` -- a PAT as described above. (Named
  `PR_AGENT_GITHUB_TOKEN` rather than `GITHUB_TOKEN` because GitHub reserves
  that name for the workflow's own auto-generated token, which doesn't have
  the scopes the agent needs to post reviews as itself.)

The workflow uploads the JSON summary as a build artifact on every run.

## Configuration

See `config/agent.yaml` for:

- `model`: provider/model name and `effort` level (thinking depth vs. cost --
  `low`/`medium`/`high`/`xhigh`/`max`). Defaults to `claude-opus-5`. Swap to
  `claude-sonnet-5` for a cheaper default if running on every PR across many
  repos gets expensive; `claude-haiku-4-5` is available for very
  high-volume, low-stakes repos but is noticeably weaker at deep bug-finding.
- `mcp_servers`: the GitHub MCP endpoint. Defaults to the hosted
  `https://api.githubcopilot.com/mcp/`; override with the `GITHUB_MCP_URL`
  env var to point at a local/self-hosted server instead.
- `review_rules.skip_patterns`: glob patterns for files the agent should
  never comment on.
- `review_rules.max_files_per_review`: soft cap communicated to the model for
  very large diffs.
- `review_rules.severity_gate`: informational -- the model is instructed to
  request changes on any `[HIGH]` finding regardless of this value; kept
  here so downstream CI logic can key off it too.

Note: `temperature`/`top_p`/`top_k` are intentionally not configurable here.
Claude Opus 5 (and the wider 4.6+ model family) rejects non-default sampling
parameters with an API error -- response depth is controlled via `effort`
instead.

## Idempotent re-reviews

If `pull_request: synchronize` fires again (someone pushes a fix), the agent
doesn't start from scratch or duplicate its earlier findings. It has no local
storage -- this runs as a stateless CI job -- so all of this state lives in
GitHub itself, read back at the start of every run (`GitHubMCPToolkit.load_review_state`
in `tools/github_tools.py`):

- **Nothing to do:** every submitted review body ends with a hidden marker
  (`<!-- pr-review-agent: reviewed-commit=<sha> -->`). If the PR's current
  head commit matches the marker in the agent's own most recent review, the
  run short-circuits before any LLM call or tool invocation -- see the
  `"skipped": true` shape in the JSON output.
- **No duplicate inline comments:** before the model runs, the agent fetches
  every unresolved review-comment thread it authored on this PR
  (`pull_request_read` method `get_review_comments`, paginated) into a
  `(file, line)` set. `post_review_comment` checks that set and silently
  no-ops instead of posting a duplicate -- the model doesn't need to track
  this itself, and the run's JSON summary reports how many were skipped
  (`skipped_duplicate_comments`).
- **Known limitation:** matching is exact `(file, line)`. The same
  conceptual issue described again with a slightly different line number
  (the model doesn't always land on the identical line across runs) isn't
  recognized as a duplicate and gets a second comment. This is a real
  limitation, not a corner case -- catch it in review rather than assume
  every re-run is fully deduplicated.
- **Self-review:** GitHub rejects `APPROVE`/`REQUEST_CHANGES` from a PR's own
  author -- the agent's GitHub identity is often also the repo owner in a
  personal/test setup. `post_pr_review` detects this up front and downgrades
  to `COMMENT` with a note in the body explaining why, rather than crashing
  with a stranded pending review (which then blocks every future run until
  manually deleted -- GitHub allows only one pending review per user per PR).

## A note on the GitHub MCP tool names

The GitHub MCP server's exact tool names have shifted across versions, so
`tools/github_tools.py` resolves each underlying capability against a list of
candidate names on the connected server rather than hard-coding one name, and
raises a clear error naming what it expected vs. what's actually available if
none match. If you're on a server version with different names, extend the
`_CANDIDATE_NAMES` dict at the top of that file.

Inline comments use GitHub's **pending review** model rather than posting each
comment as a standalone API call: `post_review_comment` lazily starts one
pending review per PR (on its first call), adds each finding to it, and
`post_pr_review` submits that pending review with the final body + verdict.
This is the same batching the official `github-mcp-server` toolset uses --
it avoids sending one email notification per inline comment. If your server
doesn't expose `create_pending_pull_request_review` /
`add_comment_to_pending_review` / `submit_pending_pull_request_review` under
those names, add the equivalents to `_CANDIDATE_NAMES`.

## Project structure

```
pr-review-agent/
├── agent.py                 # CLI entry point + AgentExecutor wiring
├── tools/
│   ├── github_tools.py      # GitHub MCP -> LangChain tool wrappers
│   └── diff_parser.py       # Unified diff parsing + trivial-file filtering
├── prompts/
│   └── review_prompt.py     # System + human prompt templates
├── config/
│   └── agent.yaml           # Model, MCP endpoint, review rules
├── sandbox/
│   └── Dockerfile           # Isolated runtime for the agent
├── .github/workflows/
│   └── pr-review.yml        # Auto-trigger on PR open/sync
├── requirements.txt
├── .env.example
└── README.md
```
