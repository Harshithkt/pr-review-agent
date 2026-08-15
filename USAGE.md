# PR Review Agent — User Guide

An automated code reviewer for GitHub pull requests. It reads the diff, posts
inline comments on specific lines, and submits one review with a verdict of
`APPROVE`, `REQUEST_CHANGES`, or `COMMENT`.

It runs as a container in CI. One process reviews one pull request and exits —
there is no server to keep running and no database to maintain.

**Contents**

1. [What it does](#1-what-it-does)
2. [Before you start](#2-before-you-start)
3. [Set up the reviewer account](#3-set-up-the-reviewer-account)
4. [Install it on a repository](#4-install-it-on-a-repository)
5. [Run it by hand](#5-run-it-by-hand)
6. [Reading the output](#6-reading-the-output)
7. [Configuration](#7-configuration)
8. [What happens on re-reviews](#8-what-happens-on-re-reviews)
9. [Cost and model choice](#9-cost-and-model-choice)
10. [Troubleshooting](#10-troubleshooting)
11. [Limits worth knowing](#11-limits-worth-knowing)

---

## 1. What it does

On every pull request — when it is opened, and again on each new push — the
agent:

1. Reads the PR's diff, metadata, changed files, and CI status.
2. Works out which files are worth reviewing, skipping lockfiles, generated
   bundles, vendored code, and whitespace-only changes.
3. Looks for correctness bugs, security problems, performance issues, poor
   error handling, and missing test coverage.
4. Posts an inline comment on each finding, tagged `[HIGH]`, `[MEDIUM]`, or
   `[LOW]`, with a specific suggested fix.
5. Submits one review with a summary and a verdict.

All the findings go out as a **single review**, so the PR author gets one
notification no matter how many comments there are.

A real example — five findings on a 68-line pull request:

```
newsletter.js:7   [HIGH]   innerHTML with unescaped user input (XSS)
newsletter.js:11  [MEDIUM] email validation only checks for "@"
newsletter.js:15  [MEDIUM] fetch has no response.ok check and no try/catch
newsletter.js:50  [MEDIUM] off-by-one: loop skips the last subscriber
index.html:54     [MEDIUM] type="text" on an email input disables validation
                  →  verdict: REQUEST_CHANGES
```

---

## 2. Before you start

You need three things:

| | What | Where to get it |
|---|---|---|
| **Anthropic API key** | Powers the review | [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys) |
| **A GitHub account for the bot** | The identity that posts reviews | See [section 3](#3-set-up-the-reviewer-account) |
| **Docker** *(CI only)* | Runs the agent | Already present on GitHub Actions runners |

To run it locally instead of in CI, you need **Python 3.11 or 3.12**. Not 3.13
or newer — the pinned LangChain version fails to import there.

---

## 3. Set up the reviewer account

**Use a dedicated bot account, not your own.** This matters more than it looks.

GitHub does not let anyone approve or request changes on their *own* pull
request. If the agent's token belongs to a developer on the team, then that
developer's PRs get silently downgraded to a plain `COMMENT` — no
`REQUEST_CHANGES`, ever. One person quietly receives weaker reviews than
everyone else, and nothing warns you.

A separate account also limits the damage if the token leaks: a bot invited to
three repositories can reach three repositories, whereas a team member's token
reaches everything they can see.

**Steps:**

1. Create a new GitHub account — `acme-review-bot`, or similar.
2. Invite it to your organisation and give it **Write** access to the
   repositories it should review.
3. Sign in as that account and go to
   [github.com/settings/tokens](https://github.com/settings/tokens) →
   **Generate new token (classic)**.
4. Tick the **`repo`** scope. That is all it needs.
5. Copy the token — GitHub shows it only once.

> **Use a classic token, not a fine-grained one.** Fine-grained tokens are
> restricted to repositories owned by the account that created them. Pointed at
> another account's repository, they return `404 Not Found`, which looks like a
> missing repository rather than a permissions problem and wastes an afternoon.

---

## 4. Install it on a repository

**a. Add the two secrets.** In the repository: **Settings → Secrets and
variables → Actions → New repository secret**.

| Secret name | Value |
| --- | --- |
| `ANTHROPIC_API_KEY` | Your Anthropic API key |
| `PR_AGENT_GITHUB_TOKEN` | The bot account's token from section 3 |

The GitHub token secret is deliberately *not* called `GITHUB_TOKEN` — GitHub
reserves that name for the workflow's own auto-generated token, which lacks the
permissions needed to post reviews.

**b. Copy in the agent.** Add these to the repository you want reviewed:

```
.github/workflows/pr-review.yml
agent.py
config/agent.yaml
prompts/
tools/
sandbox/Dockerfile
requirements.txt
```

**c. That's it.** Open a pull request. The workflow builds the container and
runs the agent, and the review appears within a few minutes.

Each run also uploads its JSON summary as a build artifact, under
**Actions → the run → Artifacts → pr-review-summary**.

---

## 5. Run it by hand

Useful for trying it out, or for reviewing a PR on demand.

```bash
# One-time setup
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# then edit .env and fill in the two keys
```

Your `.env` needs:

```bash
ANTHROPIC_API_KEY=sk-ant-...
GITHUB_PERSONAL_ACCESS_TOKEN=ghp_...
```

Then:

```bash
python agent.py --repo owner/repository --pr 42
```

The agent prints its tool calls as it works, then a JSON summary at the end. To
see only the summary:

```bash
python agent.py --repo owner/repository --pr 42 2>/dev/null | tail -40
```

To point at a different config file:

```bash
python agent.py --repo owner/repository --pr 42 --config config/agent.yaml
```

**Via Docker instead:**

```bash
docker build -t pr-review-agent -f sandbox/Dockerfile .
docker run --rm --env-file .env pr-review-agent --repo owner/repository --pr 42
```

---

## 6. Reading the output

Every run prints a JSON summary. It is built from the actions the agent
actually took, not from anything the model wrote, so it stays accurate even if
the model's closing message is rambling or malformed.

```json
{
  "repo": "acme/web",
  "pr_number": 42,
  "skipped": false,
  "files_reviewed": 3,
  "total_comments": 5,
  "issues_by_severity": { "HIGH": 1, "MEDIUM": 4, "LOW": 0, "UNSPECIFIED": 0 },
  "verdict": "REQUEST_CHANGES",
  "severity_gate": "HIGH",
  "gate_escalated": false,
  "review_posted": true,
  "inline_comments_attached": true,
  "head_sha": "d611d604...",
  "skipped_duplicate_comments": 0,
  "skipped_filtered_comments": 0
}
```

The fields that tell you whether a run went well:

| Field | Meaning |
| --- | --- |
| `review_posted` | **The one to check.** `false` means nothing reached GitHub. |
| `verdict` | `APPROVE`, `REQUEST_CHANGES`, `COMMENT`, or `null` if no review was submitted. |
| `files_reviewed` | Files considered after skip patterns and the file cap. |
| `skipped` | `true` when this commit had already been reviewed — see [section 8](#8-what-happens-on-re-reviews). |
| `gate_escalated` | `true` if the severity gate forced `REQUEST_CHANGES`. |
| `inline_comments_attached` | `false` if GitHub rejected the line anchors and findings were listed in the review body instead. |
| `skipped_duplicate_comments` | Findings suppressed because they were already flagged. |
| `skipped_filtered_comments` | Findings dropped for being on an excluded file. |

To fail a CI job when the agent requests changes, key off the verdict:

```bash
python agent.py --repo "$REPO" --pr "$PR" > summary.json
python -c "
import json,sys
v = json.load(open('summary.json'))['verdict']
sys.exit(1 if v == 'REQUEST_CHANGES' else 0)"
```

---

## 7. Configuration

Everything lives in `config/agent.yaml`. The rules that constrain the review are
enforced in code, not merely suggested to the model — a finding that breaks one
is dropped whether or not the model cooperates.

```yaml
model:
  name: claude-opus-5
  effort: high            # low | medium | high | xhigh | max

github:
  api_url: https://api.github.com
  auth_env: GITHUB_PERSONAL_ACCESS_TOKEN

review_rules:
  skip_patterns:          # never comment on these
    - "*.lock"
    - "dist/*"
    - "package-lock.json"
  max_files_per_review: 25
  severity_gate: HIGH     # any finding at/above this forces REQUEST_CHANGES

sandbox:
  allowed_hosts:          # the API host must be on this list, or startup fails
    - api.anthropic.com
    - api.github.com
```

**The settings you are most likely to change:**

- **`model.name`** — `claude-sonnet-5` is cheaper and faster if you are running
  across many repositories. `claude-opus-5` finds more.
- **`review_rules.skip_patterns`** — add your own generated directories. Delete
  the key entirely to use the built-in defaults; an empty list means review
  everything.
- **`review_rules.severity_gate`** — set to `MEDIUM` for a stricter gate, or
  `LOW` to block on anything at all.
- **`github.api_url`** — for GitHub Enterprise Server, set this to
  `https://your-host/api/v3` **and** add that host to `sandbox.allowed_hosts`,
  or the agent refuses to start.

There is deliberately no `temperature` setting. Claude Opus 5 rejects custom
sampling parameters outright; use `effort` to trade depth against cost.

---

## 8. What happens on re-reviews

When someone pushes a fix, the workflow runs again. The agent does not start
from scratch or repeat itself. It keeps no local state — everything it needs is
read back from GitHub at the start of each run.

- **Same commit as last time?** The run exits immediately, before any model call
  is made. It costs nothing. You will see `"skipped": true`.
- **New commits?** It reviews what changed, and stays silent on anything it has
  already flagged at the same location that is still unresolved.
- **Resolve a comment thread** and the agent is free to raise that issue again
  if the problem comes back.

One caveat: duplicate detection matches on the exact file *and line number*. If
the model describes the same issue one line off on a later run, it will not be
recognised as a duplicate and you will get a second comment.

---

## 9. Cost and model choice

Each review is one chain of model calls: at most six rounds of tool use, 8,192
output tokens per call. Cost scales with the size of the diff, since the whole
diff goes into the prompt.

Levers, cheapest first:

1. **Lower `model.effort`** to `medium` or `low`. Least disruptive.
2. **Switch `model.name` to `claude-sonnet-5`.** Substantially cheaper, still
   strong at review.
3. **Tighten `skip_patterns` and `max_files_per_review`** so less of each diff
   is examined.

The agent does not currently report token usage or cost in its summary. If you
are rolling it out widely, track spend from the Anthropic console.

**On smaller models:** the agent runs a multi-step tool-calling loop, and weaker
models handle that noticeably worse. In testing, a small model given a
1,269-line diff read everything and then returned nothing at all — no comments,
no review. If you see `review_posted: false` on large PRs, the model is the
cause, not the configuration.

---

## 10. Troubleshooting

### `ERROR: GITHUB_PERSONAL_ACCESS_TOKEN is not set`

The variable is missing from `.env`, or from the workflow's secrets. If you
renamed it via `github.auth_env` in the config, the error names whichever
variable it actually expects.

### `GitHub API 401 ... Bad credentials`

The token has expired or been revoked. Generate a new one (section 3). Check it
in one command:

```bash
curl -s -o /dev/null -w "%{http_code}\n" \
  -H "Authorization: Bearer ghp_your_token" https://api.github.com/user
```

`200` is good. `401` means the token is dead.

### `GitHub API 404` on a repository you know exists

Almost always a **fine-grained** token pointed at a repository owned by a
different account. Use a classic token with the `repo` scope.

### The verdict is `COMMENT` when you expected `REQUEST_CHANGES`

The agent's account is also the PR author, and GitHub forbids approving or
requesting changes on your own pull request. The agent downgrades on purpose and
explains why in the review body. Fix it by using a separate bot account
(section 3).

### `review_posted: false` and `verdict: null`

The model finished without submitting the review, so nothing was posted. Usually
the diff was too large. Options:

- Lower `max_files_per_review` so less is under review at once.
- Use a stronger model.
- Raise the iteration budget: `max_iterations=6` in the `AgentExecutor(...)`
  call in `agent.py`.

### `GitHub API host ... is not in sandbox.allowed_hosts`

The configured `github.api_url` — or the `GITHUB_API_URL` environment variable —
points somewhere not on the allowlist. Add the host to `sandbox.allowed_hosts`,
or correct the URL. This check is intentional: it stops a mistyped variable from
sending your token to the wrong place.

### `WARNING: could not read review-thread resolution via GraphQL`

Harmless. The agent falls back to treating every previous comment as still open,
so at worst it stays quiet about something already fixed. It will not
double-post.

### The workflow never runs

Confirm `.github/workflows/pr-review.yml` is on the repository's **default
branch**. GitHub only picks up workflow files from there.

---

## 11. Limits worth knowing

Be aware of these before relying on it:

- **It does not block merges.** The verdict is an ordinary review, not a
  required status check. Making it a merge gate is a separate, deliberate
  decision — add a branch protection rule.
- **It cannot push, merge, or change code.** It only writes review comments.
- **It reviews the diff, not the whole codebase.** It cannot see that a function
  you changed is called unsafely somewhere it was not shown.
- **It will sometimes be wrong.** Treat findings as a well-informed colleague's
  first pass, not a verdict. The `[HIGH]` tags are worth reading carefully; the
  `[LOW]` ones are suggestions.
- **Nothing is posted until the review is submitted.** If a run dies partway
  through, no partial review is left on the PR — but the findings are lost too.
- **Network egress is not restricted by the container.** `sandbox.allowed_hosts`
  stops the *agent* from calling an unapproved GitHub host; it is not a firewall.
  Enforce real egress rules at your network layer if you need them.
