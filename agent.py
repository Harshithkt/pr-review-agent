#!/usr/bin/env python3
"""
PR Review Agent -- entry point.

Usage:
    python agent.py --repo owner/name --pr 42
    python agent.py --repo owner/name --pr 42 --config config/agent.yaml

Runs a LangChain tool-calling agent (backed by Claude, talking to the GitHub
API) end-to-end against a single pull request, then prints a JSON summary
(files reviewed, issues by severity, verdict) to stdout for logging/CI.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"
# OpenRouter's slug matches the first-party Anthropic model ID under an
# `anthropic/` namespace.
DEFAULT_OPENROUTER_MODEL = "anthropic/claude-opus-5"

NEBIUS_API_BASE = "https://api.tokenfactory.us-central1.nebius.com/v1/"
DEFAULT_NEBIUS_MODEL = "MiniMaxAI/MiniMax-M3"

DEFAULT_OPENAI_MODEL = "gpt-5"

# Which environment variable(s) carry each provider's credential, in the order
# `provider: auto` tries them. OPEN_AI_API_KEY is accepted alongside the
# canonical OPENAI_API_KEY because it is an easy misspelling to make and a
# silent fall-through to a different provider is worse than accepting both.
PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "nebius": ("NEBIUS_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY", "OPEN_AI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
}

from prompts.review_prompt import build_review_prompt
from tools.diff_parser import FileDiff, reviewable_files
from tools.github_tools import GitHubToolkit, github_token_env, parse_severity

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "agent.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def provider_key(provider: str) -> str | None:
    """The first non-empty credential for `provider`, or None."""
    for name in PROVIDER_KEY_ENV.get(provider, ()):
        value = os.environ.get(name)
        if value:
            return value
    return None


def resolve_provider(config: dict[str, Any]) -> tuple[str, str]:
    """(provider, credential), honouring `model.provider` in agent.yaml.

    `provider: auto` (or an absent key) picks the first provider that has a
    credential set, in PROVIDER_KEY_ENV order. Naming a provider explicitly is
    the unambiguous option: it fails loudly when that provider's key is missing
    rather than quietly reviewing with whatever else happens to be configured.
    """
    configured = str((config.get("model") or {}).get("provider") or "auto").lower()

    if configured != "auto":
        if configured not in PROVIDER_KEY_ENV:
            raise RuntimeError(
                f"Unknown model.provider {configured!r} in agent.yaml. "
                f"Expected one of: auto, {', '.join(sorted(PROVIDER_KEY_ENV))}."
            )
        key = provider_key(configured)
        if not key:
            wanted = " or ".join(PROVIDER_KEY_ENV[configured])
            raise RuntimeError(
                f"model.provider is {configured!r} but {wanted} is not set."
            )
        return configured, key

    for provider in PROVIDER_KEY_ENV:
        key = provider_key(provider)
        if key:
            return provider, key

    raise RuntimeError(
        "No model credential found. Set one of: "
        + ", ".join(sorted({n for names in PROVIDER_KEY_ENV.values() for n in names}))
    )


def build_llm(config: dict[str, Any]) -> BaseChatModel:
    model_cfg = config.get("model") or {}
    effort = model_cfg.get("effort")
    # Configurable because hosted sandboxes cap wall-clock time well below the
    # 600s default -- aiKart's "Try Me Now" allows 280s for the whole run, so a
    # single LLM call must not be allowed to consume more than that.
    timeout = model_cfg.get("timeout_seconds") or 600

    provider, api_key = resolve_provider(config)
    print(f"Using provider: {provider}", file=sys.stderr)

    # Everything except Anthropic speaks the OpenAI wire format, so it goes
    # through ChatOpenAI -- OpenAI itself on its own endpoint, the two gateways
    # with a custom base_url. `effort`/`output_config` are Anthropic Messages
    # API extensions and are not forwarded on any of those paths.
    if provider == "nebius":
        return ChatOpenAI(
            model=os.environ.get("NEBIUS_MODEL", DEFAULT_NEBIUS_MODEL),
            max_tokens=8192,
            timeout=timeout,
            max_retries=2,
            openai_api_key=api_key,
            openai_api_base=NEBIUS_API_BASE,
        )

    if provider == "openrouter":
        # Heads up: OpenRouter's free-tier catalogue changes week to week and
        # mixes in non-chat models -- verify a slug before relying on it.
        return ChatOpenAI(
            model=os.environ.get("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
            max_tokens=8192,
            timeout=timeout,
            max_retries=2,
            openai_api_key=api_key,
            openai_api_base=OPENROUTER_API_BASE,
            default_headers={
                # Optional but recommended by OpenRouter for app attribution
                # on https://openrouter.ai/rankings; harmless to leave as-is.
                "HTTP-Referer": "https://github.com/",
                "X-Title": "PR Review Agent",
            },
        )

    if provider == "openai":
        # model.name in agent.yaml names a Claude model, so it is not reused
        # here; OPENAI_MODEL is this path's own override.
        openai_model = os.environ.get("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        kwargs: dict[str, Any] = {
            "model": openai_model,
            "timeout": timeout,
            "max_retries": 2,
            "openai_api_key": api_key,
        }
        # The gpt-5 / o-series reasoning models reject `max_tokens` outright
        # (they require max_completion_tokens) and reject non-default
        # sampling parameters, so the cap is simply left off for them.
        if not re.match(r"^(gpt-5|o[1-9])", openai_model):
            kwargs["max_tokens"] = 8192
        return ChatOpenAI(**kwargs)

    # Anthropic: the documented default.
    # Deliberately no `temperature` here: Claude Opus 5 / Fable 5 / the 4.6+
    # model family reject non-default sampling parameters outright (400).
    # Response depth/cost is tuned via `effort` instead, passed as extra_body.
    model_kwargs: dict[str, Any] = {}
    if effort:
        model_kwargs["extra_body"] = {"output_config": {"effort": effort}}
    return ChatAnthropic(
        model=model_cfg.get("name", "claude-opus-5"),
        max_tokens=8192,
        timeout=timeout,
        max_retries=2,
        anthropic_api_key=api_key,
        model_kwargs=model_kwargs,
    )


async def collect_reviewable_files(
    toolkit: GitHubToolkit, repo: str, pr_number: int, config: dict[str, Any]
) -> list[FileDiff] | None:
    """The files in this PR worth reviewing, after applying
    review_rules.skip_patterns and review_rules.max_files_per_review.

    Handed to the agent as an explicit in-scope list and counted in the final
    JSON summary. Returns None if the diff couldn't be fetched or parsed --
    the review still runs, just without a pre-scoped list.
    """
    try:
        diff_text = await toolkit.fetch_pr_diff(repo, pr_number)
    except Exception as e:
        # Non-fatal: the agent fetches the diff itself via get_pr_diff, and
        # skip_patterns are enforced in post_review_comment either way. But
        # report it -- silently returning None here is exactly what used to
        # hide the fact that this entire code path was broken.
        print(
            f"WARNING: could not pre-fetch the diff for {repo}#{pr_number} "
            f"({type(e).__name__}: {e}); proceeding without a scoped file list.",
            file=sys.stderr,
        )
        return None

    rules = config.get("review_rules") or {}
    return reviewable_files(
        diff_text,
        skip_patterns=rules.get("skip_patterns"),
        max_files=rules.get("max_files_per_review"),
    )


def summarize_severity_gate(config: dict[str, Any]) -> str:
    # `or {}` / `or "HIGH"` rather than dict defaults: a YAML key present with
    # no value parses to None, which a default argument won't catch.
    rules = config.get("review_rules") or {}
    return str(rules.get("severity_gate") or "HIGH").upper()


def build_json_summary(
    toolkit: GitHubToolkit,
    files_reviewed: int | None,
    repo: str,
    pr_number: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    counts = {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNSPECIFIED": 0}
    for comment in toolkit.review_comments:
        severity = parse_severity(comment["body"])
        counts[severity] = counts.get(severity, 0) + 1

    verdict = None
    if toolkit.final_review:
        verdict = toolkit.final_review.get("event")

    return {
        "repo": repo,
        "pr_number": pr_number,
        "skipped": False,
        "files_reviewed": files_reviewed,
        "total_comments": len(toolkit.review_comments),
        "issues_by_severity": counts,
        "verdict": verdict,
        "severity_gate": summarize_severity_gate(config),
        # True if the gate fired. The verdict can still read COMMENT despite
        # this -- GitHub refuses REQUEST_CHANGES on your own PR, so the
        # self-review downgrade in post_pr_review runs after the escalation.
        "gate_escalated": toolkit.gate_escalated,
        "comments": toolkit.review_comments,
        # Findings are only on GitHub once post_pr_review runs -- a null
        # verdict means the loop ended first and nothing was posted at all.
        "review_posted": toolkit.final_review is not None,
        # True if the tooling submitted the review because the model never did.
        "review_autosubmitted": toolkit.review_autosubmitted,
        # False if GitHub rejected the line anchors and the findings were
        # folded into the review body instead of attached inline.
        "inline_comments_attached": toolkit.inline_comments_attached,
        "review_summary": (toolkit.final_review or {}).get("body"),
        "head_sha": (toolkit.final_review or {}).get("head_sha"),
        "skipped_duplicate_comments": len(toolkit.skipped_duplicate_comments),
        "skipped_filtered_comments": len(toolkit.skipped_filtered_comments),
    }


def build_skipped_summary(
    repo: str, pr_number: int, head_sha: str, config: dict[str, Any]
) -> dict[str, Any]:
    """Summary for the idempotency short-circuit: no new commits since the
    agent's last review of this PR, so nothing was re-reviewed or posted.
    Same key set as build_json_summary so downstream CI can parse either."""
    return {
        "repo": repo,
        "pr_number": pr_number,
        "skipped": True,
        "reason": f"already reviewed head commit {head_sha}; no new commits since",
        "files_reviewed": 0,
        "total_comments": 0,
        "issues_by_severity": {"HIGH": 0, "MEDIUM": 0, "LOW": 0, "UNSPECIFIED": 0},
        "verdict": None,
        "severity_gate": summarize_severity_gate(config),
        "gate_escalated": False,
        "comments": [],
        "review_posted": False,
        "review_autosubmitted": False,
        "inline_comments_attached": True,
        "review_summary": None,
        "head_sha": head_sha,
        "skipped_duplicate_comments": 0,
        "skipped_filtered_comments": 0,
    }


def build_extra_context(
    config: dict[str, Any],
    reviewable: list[FileDiff] | None,
    review_state: dict[str, Any],
) -> str:
    """Per-run guidance appended to the human turn.

    Everything stated here is *also* enforced in the tool layer. This exists
    so the agent doesn't burn iterations producing findings that
    post_review_comment / post_pr_review would reject anyway.
    """
    rules = config.get("review_rules") or {}
    max_files = rules.get("max_files_per_review")
    parts: list[str] = []

    if reviewable is not None:
        if not reviewable:
            parts.append(
                "No reviewable files: every changed file is either excluded by "
                "the configured skip patterns or is a whitespace-only change. "
                "Post no inline comments, and submit a brief APPROVE review."
            )
        else:
            capped = f" and capped at {max_files}" if max_files else ""
            listing = "\n".join(f"  - {f.path} ({f.status})" for f in reviewable)
            parts.append(
                f"In scope for this review ({len(reviewable)} file(s), already "
                f"filtered by the configured skip patterns{capped}):\n{listing}\n"
                "Comments on any other file are rejected by the tooling, so do "
                "not spend an iteration on them."
            )
    elif max_files:
        parts.append(
            f"Review at most {max_files} files if the diff is very large; "
            "prioritize files most likely to contain significant logic changes."
        )

    gate = summarize_severity_gate(config)
    if gate in {"HIGH", "MEDIUM", "LOW"}:
        parts.append(
            f"Severity gate is {gate}: if any finding you post is at or above "
            f"{gate}, the review is submitted as REQUEST_CHANGES automatically, "
            "whatever event you pass to post_pr_review."
        )

    if review_state["last_reviewed_sha"]:
        parts.append(
            f"This PR was already reviewed at commit {review_state['last_reviewed_sha']} "
            f"and has since moved to {review_state['head_sha']} ("
            f"{review_state['existing_comment_count']} unresolved comment(s) from your "
            "prior review still open). Focus on what changed since then; "
            "post_review_comment silently skips anything you already flagged "
            "that's still unresolved, so there's no need to track that yourself."
        )

    return "\n\n".join(parts)


async def run_review(repo: str, pr_number: int, config: dict[str, Any]) -> dict[str, Any]:
    toolkit = GitHubToolkit(config=config)
    try:
        return await _review(toolkit, repo, pr_number, config)
    finally:
        await toolkit.aclose()


async def submit_unsent_findings(
    toolkit: GitHubToolkit,
    tools: list,
    repo: str,
    pr_number: int,
) -> None:
    """Submit buffered findings the model never got round to sending.

    Inline comments are buffered in memory and only reach GitHub when
    post_pr_review runs, so a model that stops early -- a common failure with
    smaller models -- silently discards every finding it made. That is the
    worst possible outcome: the work was done and paid for, and thrown away.

    Rather than lose it, submit the review here using the same tool the model
    would have called, so the severity gate, the self-review downgrade and the
    rejected-anchor fallbacks all still apply. The verdict is left at COMMENT
    and allowed to escalate through the gate on its own.
    """
    if toolkit.final_review is not None or not toolkit.review_comments:
        return

    counts: dict[str, int] = {}
    for comment in toolkit.review_comments:
        severity = parse_severity(comment["body"])
        counts[severity] = counts.get(severity, 0) + 1
    breakdown = ", ".join(f"{n} {sev.lower()}" for sev, n in sorted(counts.items()))

    print(
        f"WARNING: the model finished without calling post_pr_review; "
        f"submitting {len(toolkit.review_comments)} buffered finding(s) instead.",
        file=sys.stderr,
    )

    body = (
        f"Automated review: {len(toolkit.review_comments)} finding(s) "
        f"({breakdown}). See the inline comments for details.\n\n"
        "_This summary was generated by the review tooling because the model "
        "ended its run without submitting one. The findings themselves are the "
        "model's._"
    )
    post_pr_review = next(t for t in tools if t.name == "post_pr_review")
    await post_pr_review.ainvoke(
        {"repo": repo, "pr_number": pr_number, "body": body, "event": "COMMENT"}
    )
    toolkit.review_autosubmitted = True


async def _review(
    toolkit: GitHubToolkit, repo: str, pr_number: int, config: dict[str, Any]
) -> dict[str, Any]:
    # Idempotency: ask GitHub itself whether this exact commit was already
    # reviewed (see GitHubToolkit.load_review_state -- no local storage).
    # Must happen before build_tools() since post_review_comment /
    # post_pr_review read the state this populates.
    review_state = await toolkit.load_review_state(repo, pr_number)
    if review_state["up_to_date"]:
        return build_skipped_summary(repo, pr_number, review_state["head_sha"], config)

    tools = await toolkit.build_tools()

    llm = build_llm(config)
    prompt = build_review_prompt()
    agent = create_tool_calling_agent(llm, tools, prompt)

    # No ConversationBufferMemory here: this CLI runs the executor exactly
    # once per process (one PR per invocation), so there is never a second
    # turn for cross-turn memory to feed. "Recall earlier findings within
    # this review" -- the actual requirement -- is already handled by the
    # AgentExecutor's own agent_scratchpad, which carries every tool call
    # and observation made during this single run.
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        max_iterations=6,
        verbose=True,
        return_intermediate_steps=True,
        handle_parsing_errors=True,
    )

    reviewable = await collect_reviewable_files(toolkit, repo, pr_number, config)
    files_reviewed = len(reviewable) if reviewable is not None else None

    await executor.ainvoke(
        {
            "repo": repo,
            "pr_number": pr_number,
            "extra_context": build_extra_context(config, reviewable, review_state),
        }
    )

    await submit_unsent_findings(toolkit, tools, repo, pr_number)

    return build_json_summary(toolkit, files_reviewed, repo, pr_number, config)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated PR review agent")
    parser.add_argument("--repo", required=True, help="Repository as 'owner/name'")
    parser.add_argument("--pr", required=True, type=int, help="Pull request number")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to agent.yaml (default: config/agent.yaml)",
    )
    return parser.parse_args(argv)


def main() -> None:
    load_dotenv()
    args = parse_args()
    config = load_config(args.config)

    try:
        provider, _ = resolve_provider(config)
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    # Which env var holds the GitHub token is itself config
    # (github.auth_env), so read it rather than assume the name.
    token_env = github_token_env(config)
    if not os.environ.get(token_env):
        print(f"ERROR: {token_env} is not set.", file=sys.stderr)
        sys.exit(1)

    summary = asyncio.run(run_review(args.repo, args.pr, config))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
