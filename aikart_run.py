#!/usr/bin/env python3
"""aiKart "Try Me Now" entrypoint.

Adapts the CLI agent to aiKart's sandbox runtime contract (see
aikart-manifest.yaml). The agent itself takes --repo/--pr and prints JSON to
stdout; aiKart instead supplies a JSON object of the buyer's form answers and
expects a JSON result written to a file:

    in   /aikart/input.json  (also mirrored in $AIKART_INPUT)
    out  /aikart/output.json  as {"format": ..., "response": ...}

Credentials arrive as buyer-supplied inputs rather than baked into the image:
the manifest format has no secrets mechanism, and runtime.image must be
publicly pullable, so anything embedded in it would be world-readable.

stderr is never shown to buyers, so failures are rendered into the markdown
response instead of being left to a bare non-zero exit -- a buyer seeing
"something went wrong" cannot tell a bad token from a missing PR.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import traceback
from pathlib import Path

INPUT_PATH = Path("/aikart/input.json")
OUTPUT_PATH = Path("/aikart/output.json")

# Below aiKart's 280s hard cap, leaving room to render output before the
# sandbox kills the container.
RUN_BUDGET_SECONDS = 250


def read_inputs() -> dict:
    if INPUT_PATH.is_file():
        return json.loads(INPUT_PATH.read_text())
    raw = os.environ.get("AIKART_INPUT")
    if raw:
        return json.loads(raw)
    raise RuntimeError(
        "No input found at /aikart/input.json or in $AIKART_INPUT."
    )


def write_output(markdown: str) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps({"format": "markdown", "response": markdown})
    )


def render(summary: dict) -> str:
    """The JSON summary as markdown, for display on the listing page."""
    repo, pr = summary["repo"], summary["pr_number"]
    link = f"https://github.com/{repo}/pull/{pr}"

    if summary.get("skipped"):
        return (
            f"### No new commits\n\n"
            f"[{repo}#{pr}]({link}) was already reviewed at its current commit, "
            f"so nothing was re-posted.\n\n> {summary.get('reason', '')}"
        )

    counts = summary["issues_by_severity"]
    verdict = summary.get("verdict") or "none"
    icon = {"REQUEST_CHANGES": "🔴", "COMMENT": "🟡", "APPROVE": "🟢"}.get(verdict, "⚪️")

    lines = [
        f"### {icon} {verdict.replace('_', ' ').title()} — [{repo}#{pr}]({link})",
        "",
        f"Reviewed **{summary.get('files_reviewed') or 0}** file(s) and posted "
        f"**{summary['total_comments']}** comment(s): "
        f"{counts['HIGH']} high, {counts['MEDIUM']} medium, {counts['LOW']} low.",
        "",
    ]

    if not summary.get("review_posted"):
        lines += [
            "> ⚠️ The review was **not** posted to GitHub — the model ended its "
            "run before submitting. Findings below, if any, were still collected.",
            "",
        ]
    elif summary.get("review_autosubmitted"):
        lines += [
            "> ℹ️ The model did not submit the review itself; the tooling "
            "submitted its findings on its behalf.",
            "",
        ]

    if summary.get("comments"):
        lines.append("#### Findings")
        lines.append("")
        for c in summary["comments"]:
            lines.append(f"- **`{c['file']}:{c['line']}`** — {c['body']}")
        lines.append("")

    if summary.get("review_summary"):
        lines += ["#### Summary", "", summary["review_summary"], ""]

    if not summary["total_comments"]:
        lines.append("_No issues found in the reviewed files._")

    return "\n".join(lines)


async def main() -> int:
    try:
        data = read_inputs()
    except Exception as e:
        write_output(f"### Could not start\n\n{e}")
        return 0

    repo = (data.get("repo") or "").strip()
    pr_raw = data.get("pr_number")

    if not repo or "/" not in repo:
        write_output(
            "### Invalid repository\n\n`repo` must be in `owner/name` form "
            f"— received `{repo or '(empty)'}`."
        )
        return 0
    try:
        pr_number = int(pr_raw)
    except (TypeError, ValueError):
        write_output(
            f"### Invalid pull request number\n\nReceived `{pr_raw!r}`."
        )
        return 0

    # Credentials come from the buyer's form, not the image.
    if data.get("github_token"):
        os.environ["GITHUB_PERSONAL_ACCESS_TOKEN"] = data["github_token"].strip()
    if data.get("anthropic_api_key"):
        os.environ["ANTHROPIC_API_KEY"] = data["anthropic_api_key"].strip()
        # Both alternate gateways take precedence over Anthropic in build_llm;
        # clear them so a buyer-supplied Anthropic key is actually the one used.
        os.environ.pop("NEBIUS_API_KEY", None)
        os.environ.pop("OPENROUTER_API_KEY", None)

    import agent  # imported after the environment is set

    config = agent.load_config(agent.DEFAULT_CONFIG_PATH)
    model_cfg = config.setdefault("model", {})
    model_cfg["timeout_seconds"] = RUN_BUDGET_SECONDS
    if data.get("model"):
        model_cfg["name"] = data["model"]
    if data.get("effort"):
        model_cfg["effort"] = data["effort"]
    if data.get("severity_gate"):
        config.setdefault("review_rules", {})["severity_gate"] = data["severity_gate"]

    try:
        summary = await asyncio.wait_for(
            agent.run_review(repo, pr_number, config), timeout=RUN_BUDGET_SECONDS
        )
    except asyncio.TimeoutError:
        write_output(
            "### Timed out\n\nThe review did not finish within the sandbox's "
            f"{RUN_BUDGET_SECONDS}s budget. Large diffs need more time than "
            "the hosted trial allows — try a smaller pull request, or run the "
            "agent in your own CI where the limit does not apply."
        )
        return 0
    except Exception as e:
        print(traceback.format_exc(), file=sys.stderr)
        write_output(
            f"### Review failed\n\n`{type(e).__name__}: {e}`\n\n"
            "Common causes: an expired or wrong-scope GitHub token, a "
            "repository the token cannot see, or a pull request number that "
            "does not exist."
        )
        return 0

    write_output(render(summary))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
