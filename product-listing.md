# aiKart Product Listing — PR Review Agent

Copy-paste content for the "Add your AI product" wizard. Each heading maps to
one field in the form.

---

## Product Name

```
PR Review Agent
```

## Title / Tagline

```
An automated senior reviewer on every pull request
```

## Language

`English` · Region: `India`

---

## About your AI Solution

> *Share some details about product, your expertise, and what you offer.*

```
PR Review Agent reviews GitHub pull requests the way an experienced engineer
would. It reads the diff, the PR description and the CI status, then posts
inline comments on the exact lines that need attention — each one tagged
[HIGH], [MEDIUM] or [LOW] with a specific suggested fix — and submits a single
review with a verdict of Approve, Comment or Request Changes.

It installs as a GitHub Actions workflow and runs automatically whenever a
pull request is opened or updated. There is no server to operate and no
database to maintain: each review runs in a fresh, isolated container that
exits when it is done.

The judgement is the model's; the policy is yours. Which files are reviewable,
what severity blocks a merge, and whether a finding is a duplicate are all
decided by the tool layer from a config file — so the agent cannot comment on
your lockfiles or approve past a high-severity finding, whatever the model
decides. Reviews are delivered as one batched review, so an author gets a
single notification rather than one per comment.

Works with Anthropic (Claude), OpenAI, OpenRouter or Nebius. You supply your
own model API key, so you keep direct control of model choice and spend.
```

## What problem does it solve?

> *Describe the exact pain points, inefficiencies, or workflow bottlenecks.*

```
Code review is the slowest, most interrupt-driven step in most teams' delivery
pipeline, and the quality of it varies with whoever happens to be free.

- Pull requests sit waiting for a reviewer, blocking the author on work that
  is otherwise finished.
- Reviewing is context-switching work, so it gets deferred, batched, and then
  rushed. A rushed review is a rubber stamp.
- The routine defects are the ones most often missed: unescaped user input
  reaching innerHTML, a fetch with no error handling, an off-by-one in a loop,
  a secret hardcoded into client-side code. They are boring to look for, which
  is exactly why humans skim past them.
- Reviewers rarely check the diff against what the PR description claims,
  so unrelated behaviour changes slip through unnoticed.
- Junior engineers wait longest for feedback and learn slowest as a result.
- Standards drift. What one reviewer blocks, another waves through.
```

## How it helps

> *Explain the tangible outcomes, speed improvements, cost savings, or features.*

```
- First-pass review within minutes of opening a PR, at any hour, so authors
  are never blocked waiting for a reviewer to become free.
- Catches the routine defect classes reliably: injection and XSS risks,
  hardcoded credentials, missing error handling, race conditions, off-by-one
  and loop-mutation bugs, and missing test coverage.
- Comments land on the exact file and line, each with a concrete suggested
  fix rather than a vague objection.
- Consistent standards on every PR and every repository, enforced from one
  config file instead of reviewer habit.
- Frees human reviewers to spend their attention on architecture and intent —
  the parts that actually need judgement.
- Re-reviews are incremental: push a fix and it reviews only what changed,
  never repeating a finding it has already left open, and skipping entirely
  when nothing has changed since its last review.
- One notification per review, not one per comment.
- Emits a machine-readable JSON summary — findings by severity, verdict,
  files reviewed — so CI can gate on it and you can track review load
  over time.
- Configurable merge gate: choose the severity at which the agent requests
  changes, and the tooling enforces it regardless of the model's own verdict.
- Least privilege by design: it can write review comments and nothing else.
  It cannot push commits, merge pull requests, or alter history.
```

---

## Product category

`Coding & Development`

## Target industry verticals

`Technology` · `Financial Services`

---

## Notes for the listing (not form content)

- **Logo / cover image**: not yet produced — both fields are uploads and still
  need artwork.
- **"Try / Run My Agent" step**: upload [`aikart-manifest.yaml`](aikart-manifest.yaml).
  That manifest references a public Docker image which must be built and
  pushed before the listing is submitted, and it collects the buyer's own
  GitHub token and model API key as form inputs — the manifest format has no
  secrets mechanism and the image must be publicly pullable, so credentials
  cannot be embedded in it.
- **Claims kept out deliberately**: no accuracy percentage, no "catches every
  bug", no time-saved figure. None of those are measured yet, and a listing
  claim that the trial contradicts is worse than no claim.
