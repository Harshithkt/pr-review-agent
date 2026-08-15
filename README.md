# PR Review Agent

A LangChain-based agent that reviews GitHub pull requests using Claude: it
fetches the diff, posts inline comments on specific issues, and submits a
top-level review with a verdict (APPROVE / REQUEST_CHANGES / COMMENT).

It talks to the GitHub API directly over HTTPS — there is no MCP server or
other intermediary to run, authorise or keep in sync. The only external
services involved are `api.anthropic.com` and `api.github.com`.

> **Just want to use it?** See **[USAGE.md](USAGE.md)** — setting up the bot
> account, installing it on a repository, reading the output, and
> troubleshooting. The rest of this README is about how it works internally.

## How it works

- `agent.py` builds a LangChain `AgentExecutor` (tool-calling agent, Claude
  as the model) and runs it against one PR at a time.
- `tools/github_tools.py` wraps the GitHub API in six LangChain tools:
  `get_pr_diff`, `get_pr_metadata`, `get_pr_files`, `post_review_comment`,
  `post_pr_review`, `check_ci_status`.
- `tools/diff_parser.py` parses the unified diff into per-file hunks and
  filters out lockfiles/generated/vendored files and whitespace-only diffs.
  The result is both the `files_reviewed` count and the explicit in-scope
  file list handed to the model.
- `prompts/review_prompt.py` holds the system prompt the agent follows.
- The agent prints a JSON summary to stdout at the end
  (`files_reviewed`, `issues_by_severity`, `verdict`, the full list of
  comments posted) built from the actual tool calls made, not from the
  model's free-text answer -- so it stays accurate even if the model's final
  message is chatty or malformed.

Everything in `config/agent.yaml` that constrains the review is enforced in
the tool layer, *below* the model, so a finding that breaks a rule is dropped
whether or not the model cooperates. The prompt is told about the rules too,
but only so the agent doesn't waste iterations producing work the tools would
reject. See [Configuration](#configuration).

## Setup

### 1. Create tokens

- **Anthropic API key**: [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys)
- **GitHub token**: a fine-grained PAT scoped to the target repo(s) with
  "Pull requests: Read and write" and "Contents: Read", or a classic PAT with
  the `repo` and `read:user` scopes. The same token is used for the one
  GraphQL query (review-thread resolution); both PAT types support it, and if
  it is rejected the agent degrades rather than fails.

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
enforce the `sandbox.allowed_hosts` list from `config/agent.yaml` as a real
egress policy, do it at your deployment's network layer (egress proxy,
firewall rules, container platform network policy). What the agent enforces
on its own is narrower: it refuses to start if its configured GitHub API host
isn't on that list.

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

Every key in that file is read by the code, and every rule that constrains the
review is enforced in `tools/github_tools.py` rather than left to the prompt:

| Key | Effect | Enforced in |
| --- | --- | --- |
| `model.name` / `model.effort` | Model and thinking depth vs. cost (`low`…`max`). Defaults to `claude-opus-5`. Swap to `claude-sonnet-5` for a cheaper default across many repos; `claude-haiku-4-5` is available for high-volume, low-stakes repos but is noticeably weaker at deep bug-finding. | `agent.py:build_llm` |
| `github.api_url` | GitHub API base URL. Defaults to `https://api.github.com`; override with the `GITHUB_API_URL` env var, or set it here for GitHub Enterprise Server (`https://<host>/api/v3`). | `GitHubToolkit.__init__` |
| `github.auth_env` | Which environment variable holds the GitHub token. Checked at startup by name, so renaming it here is enough. | `GitHubToolkit.__init__` |
| `sandbox.allowed_hosts` | The GitHub API host must appear here, or the run fails before any request is made. Stops a stray `GITHUB_API_URL` sending the token somewhere unapproved. Not egress enforcement — see [Running in the sandbox](#running-in-the-sandbox-docker). | `GitHubToolkit.__init__` |
| `review_rules.skip_patterns` | Glob patterns the agent must not comment on. Applied up front to build the in-scope file list, *and* re-checked on every comment — a finding on a matching file is dropped and counted in `skipped_filtered_comments`. Remove the key to fall back to `diff_parser.DEFAULT_SKIP_PATTERNS`; an empty list means "skip nothing". | `post_review_comment` |
| `review_rules.max_files_per_review` | Caps the in-scope file list for very large diffs, after skip patterns and whitespace-only changes are removed. | `agent.py:collect_reviewable_files` |
| `review_rules.severity_gate` | If any finding posted in the run is at or above this severity, the review is submitted as `REQUEST_CHANGES` regardless of the event the model chose. Reported as `gate_escalated` in the JSON summary. | `post_pr_review` |

Note: `temperature`/`top_p`/`top_k` are intentionally not configurable here.
Claude Opus 5 (and the wider 4.6+ model family) rejects non-default sampling
parameters with an API error -- response depth is controlled via `effort`
instead.

## Idempotent re-reviews

If `pull_request: synchronize` fires again (someone pushes a fix), the agent
doesn't start from scratch or duplicate its earlier findings. It has no local
storage -- this runs as a stateless CI job -- so all of this state lives in
GitHub itself, read back at the start of every run (`GitHubToolkit.load_review_state`
in `tools/github_tools.py`):

- **Nothing to do:** every submitted review body ends with a hidden marker
  (`<!-- pr-review-agent: reviewed-commit=<sha> -->`). If the PR's current
  head commit matches the marker in the agent's own most recent review, the
  run short-circuits before any LLM call or tool invocation -- see the
  `"skipped": true` shape in the JSON output.
- **No duplicate inline comments:** before the model runs, the agent fetches
  every unresolved review-comment thread it authored on this PR (paginated
  GraphQL, see above) into a `(file, line)` set. `post_review_comment` checks
  that set and silently no-ops instead of posting a duplicate -- the model
  doesn't need to track this itself, and the run's JSON summary reports how
  many were skipped (`skipped_duplicate_comments`). The same check also
  catches the model commenting twice on one line within a single run.
- **Known limitation:** matching is exact `(file, line)`. The same
  conceptual issue described again with a slightly different line number
  (the model doesn't always land on the identical line across runs) isn't
  recognized as a duplicate and gets a second comment. This is a real
  limitation, not a corner case -- catch it in review rather than assume
  every re-run is fully deduplicated.
- **Self-review:** GitHub rejects `APPROVE`/`REQUEST_CHANGES` from a PR's own
  author -- the agent's GitHub identity is often also the repo owner in a
  personal/test setup. `post_pr_review` detects this up front and downgrades
  to `COMMENT`, with a note in the review body explaining why, rather than
  letting the submit fail and losing the findings with it.

## How the review reaches GitHub

`post_review_comment` does **not** call the API. It validates the finding
(skip patterns, duplicates) and buffers it in memory. `post_pr_review` then
sends the summary, the verdict and every buffered comment as the `comments`
array of a single `POST /repos/{owner}/{repo}/pulls/{n}/reviews` call.

One request, one email to the PR author however many findings there are, and
no way to leave a half-built review stranded on the PR if the run dies partway
through. The trade-off is that **nothing is visible on GitHub until
`post_pr_review` runs** — if the agent exhausts its iteration budget first,
the findings are lost. `verdict: null` and `review_posted: false` in the JSON
summary are the tell.

Two fallbacks keep a rejected submit from losing the review:

- If GitHub refuses the event (org policy can reject what the self-review
  check below can't predict), it retries as `COMMENT`.
- If GitHub rejects the inline anchors — a line the model chose may not be
  part of the diff, and one bad anchor invalidates the whole review — it
  retries without them and folds the findings into the review body as a
  list. `inline_comments_attached: false` records that this happened.

GitHub endpoints used, all with the same token:

| Purpose | Endpoint |
| --- | --- |
| Own identity | `GET /user` |
| PR metadata, and the raw diff | `GET /repos/{o}/{r}/pulls/{n}` |
| Per-file patches | `GET /repos/{o}/{r}/pulls/{n}/files` |
| Prior reviews (commit marker) | `GET /repos/{o}/{r}/pulls/{n}/reviews` |
| CI state | `GET /repos/{o}/{r}/commits/{sha}/check-runs` and `/status` |
| Submit the review | `POST /repos/{o}/{r}/pulls/{n}/reviews` |
| Review-thread resolution | `POST /graphql` |

The GraphQL call is there because REST exposes inline review comments but not
whether their thread has been **resolved**, and that field decides whether a
prior finding gets re-flagged. If the query fails, the agent falls back to
REST and treats every prior comment of its own as still open — the
conservative direction, since the cost is staying quiet about something
already addressed rather than posting a duplicate.

## Project structure

```
pr-review-agent/
├── agent.py                 # CLI entry point + AgentExecutor wiring
├── tools/
│   ├── github_tools.py      # GitHub API -> LangChain tool wrappers
│   └── diff_parser.py       # Unified diff parsing + trivial-file filtering
├── prompts/
│   └── review_prompt.py     # System + human prompt templates
├── config/
│   └── agent.yaml           # Model, GitHub endpoint, review rules
├── sandbox/
│   └── Dockerfile           # Isolated runtime for the agent
├── .github/workflows/
│   └── pr-review.yml        # Auto-trigger on PR open/sync
├── requirements.txt
├── .env.example
└── README.md
```
