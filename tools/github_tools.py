"""
LangChain Tool wrappers around the GitHub MCP server.

The current official GitHub MCP server (https://github.com/github/github-mcp-server)
consolidates most per-capability actions into a small number of method-dispatched
tools rather than one tool per action -- e.g. `pull_request_read` takes a `method`
param ("get" | "get_diff" | "get_files" | "get_check_runs" | ...) instead of exposing
separate get_pull_request / get_pull_request_diff / get_pull_request_files tools.
Verified directly against a live server's `tools/list` response and tool
`args_schema`s (see git history for the exact query used).

Six LangChain tools are exposed to the agent, matching the PR-review prompt's contract:
    get_pr_diff, get_pr_metadata, get_pr_files, post_review_comment,
    post_pr_review, check_ci_status

Underlying GitHub MCP tools used:
    pull_request_read           (method: get | get_diff | get_files | get_check_runs
                                          | get_reviews | get_review_comments)
    pull_request_review_write   (method: create | submit_pending)
    add_comment_to_pending_review
    get_me

Idempotency across re-reviews (see load_review_state()): the agent has no
local persistence (it runs as a stateless CI job), so "have I reviewed this
commit before, and did I already flag this file:line" is answered entirely
from GitHub's own API -- a marker embedded in the agent's last review body,
plus existing unresolved review-comment threads authored by the agent.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from typing import Any, Optional

from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, Field

DEFAULT_GITHUB_MCP_URL = "https://api.githubcopilot.com/mcp/"

# Embedded in every submitted review body so a later run can tell whether the
# PR's head commit has already been reviewed, without any local storage.
REVIEWED_MARKER_PREFIX = "pr-review-agent: reviewed-commit="
_REVIEWED_MARKER_RE = re.compile(
    re.escape(REVIEWED_MARKER_PREFIX) + r"([0-9a-fA-F]{40})"
)


def _reviewed_marker(head_sha: str) -> str:
    return f"<!-- {REVIEWED_MARKER_PREFIX}{head_sha} -->"


# Ordered candidate names per underlying capability -- first match against the
# live server's tool list wins. Extend these lists if your GitHub MCP server
# version uses different names than the current (2026) consolidated toolset.
_CANDIDATE_NAMES: dict[str, list[str]] = {
    "pull_request_read": ["pull_request_read", "get_pull_request"],
    "pull_request_review_write": [
        "pull_request_review_write",
        "create_pull_request_review",
    ],
    "add_comment_to_pending_review": ["add_comment_to_pending_review"],
    "get_me": ["get_me"],
}


class GitHubMCPToolkit:
    """Connects to the GitHub MCP server and exposes the six review-agent tools."""

    def __init__(self, mcp_url: Optional[str] = None, github_token: Optional[str] = None):
        self.mcp_url = mcp_url or os.environ.get("GITHUB_MCP_URL", DEFAULT_GITHUB_MCP_URL)
        self.github_token = github_token or os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
        if not self.github_token:
            raise RuntimeError(
                "GITHUB_PERSONAL_ACCESS_TOKEN is not set. Create a token with 'repo' "
                "and 'read:user' scopes and export it before running the agent."
            )
        self._client = MultiServerMCPClient(
            {
                "github": {
                    "transport": "streamable_http",
                    "url": self.mcp_url,
                    "headers": {"Authorization": f"Bearer {self.github_token}"},
                }
            }
        )
        self._raw_tools_by_name: dict[str, Any] = {}
        # Which (owner, repo, pr_number) already has a pending review started --
        # post_review_comment lazily creates one on first use per PR. The agent
        # can (and does) issue several post_review_comment tool calls in the
        # same turn, run concurrently via asyncio.gather -- without a lock,
        # two concurrent calls both see "not started yet" and both try to
        # create a pending review, and GitHub allows only one per user per PR.
        self._pending_review_started: set[tuple[str, str, int]] = set()
        self._pending_review_locks: dict[tuple[str, str, int], asyncio.Lock] = {}
        # Tracks every post_review_comment / post_pr_review call so agent.py can
        # build a deterministic JSON summary from real tool invocations instead
        # of trusting the model's final free-text answer.
        self.review_comments: list[dict[str, Any]] = []
        self.final_review: Optional[dict[str, Any]] = None
        # Populated by load_review_state() -- idempotency state for re-reviews.
        self.skipped_duplicate_comments: list[dict[str, Any]] = []
        self._own_login: Optional[str] = None
        self._head_sha: Optional[str] = None
        self._last_reviewed_sha: Optional[str] = None
        self._pr_author_login: Optional[str] = None
        self._existing_comment_locations: set[tuple[str, int]] = set()

    async def _load_raw_tools(self) -> None:
        if self._raw_tools_by_name:
            return
        raw_tools = await self._client.get_tools()
        self._raw_tools_by_name = {t.name: t for t in raw_tools}

    def _resolve(self, capability: str) -> Any:
        candidates = _CANDIDATE_NAMES.get(capability, [])
        for name in candidates:
            if name in self._raw_tools_by_name:
                return self._raw_tools_by_name[name]
        available = ", ".join(sorted(self._raw_tools_by_name)) or "<none loaded>"
        raise RuntimeError(
            f"None of the expected GitHub MCP tool names for '{capability}' "
            f"({candidates}) were found on the connected server. "
            f"Available tools: {available}"
        )

    @staticmethod
    def _split_repo(repo: str) -> tuple[str, str]:
        if "/" not in repo:
            raise ValueError(f"repo must be in 'owner/name' form, got: {repo!r}")
        owner, name = repo.split("/", 1)
        return owner, name

    async def _read_pr(
        self, owner: str, name: str, pr_number: int, method: str
    ) -> Any:
        tool = self._resolve("pull_request_read")
        return await tool.ainvoke(
            {"owner": owner, "repo": name, "pullNumber": pr_number, "method": method}
        )

    async def _get_own_login(self) -> str:
        if self._own_login is None:
            tool = self._resolve("get_me")
            result = _as_json(await tool.ainvoke({}))
            self._own_login = result["login"]
        return self._own_login

    async def load_review_state(self, repo: str, pr_number: int) -> dict[str, Any]:
        """Fetch idempotency state for this PR from GitHub itself (no local
        storage): the current head commit SHA, the SHA this agent last
        reviewed (parsed from a marker in its own prior review body, if any),
        and the (file, line) locations that already have an unresolved
        comment thread from this agent -- so post_review_comment can skip
        re-flagging them and post_pr_review can skip a no-op re-review.

        Must be called before build_tools() is used (the tools it returns
        read the state this populates). Idempotent to call more than once."""
        await self._load_raw_tools()
        owner, name = self._split_repo(repo)
        own_login = await self._get_own_login()

        metadata = _as_json(await self._read_pr(owner, name, pr_number, "get"))
        self._head_sha = metadata["head"]["sha"]
        self._pr_author_login = metadata.get("user", {}).get("login")

        reviews = _as_json(await self._read_pr(owner, name, pr_number, "get_reviews"))
        own_reviews = [
            r for r in reviews if r.get("user", {}).get("login") == own_login and r.get("body")
        ]
        own_reviews.sort(key=lambda r: r.get("submitted_at") or "", reverse=True)
        self._last_reviewed_sha = None
        for review in own_reviews:
            match = _REVIEWED_MARKER_RE.search(review["body"])
            if match:
                self._last_reviewed_sha = match.group(1)
                break

        self._existing_comment_locations = set()
        after: Optional[str] = None
        for _ in range(20):  # hard cap: 20 pages is generous for a PR review
            args: dict[str, Any] = {
                "owner": owner,
                "repo": name,
                "pullNumber": pr_number,
                "method": "get_review_comments",
            }
            if after:
                args["after"] = after
            page = _as_json(await self._resolve("pull_request_read").ainvoke(args))
            for thread in page.get("review_threads", []):
                if thread.get("is_resolved"):
                    continue
                for comment in thread.get("comments", []):
                    if comment.get("author") == own_login:
                        self._existing_comment_locations.add(
                            (comment["path"], comment["line"])
                        )
                        break
            page_info = page.get("pageInfo", {})
            if not page_info.get("hasNextPage"):
                break
            after = page_info.get("endCursor")

        up_to_date = (
            self._last_reviewed_sha is not None
            and self._last_reviewed_sha == self._head_sha
        )
        return {
            "head_sha": self._head_sha,
            "last_reviewed_sha": self._last_reviewed_sha,
            "up_to_date": up_to_date,
            "existing_comment_count": len(self._existing_comment_locations),
        }

    async def _ensure_pending_review(self, owner: str, name: str, pr_number: int) -> None:
        """Start a pending review for this PR if one hasn't been started yet.
        Idempotent and concurrency-safe per (owner, repo, pr_number) for the
        life of this toolkit -- see the lock note on _pending_review_locks."""
        key = (owner, name, pr_number)
        # Dict lookup/insert is synchronous (no `await` in between), so this
        # can't itself race even with concurrent callers.
        lock = self._pending_review_locks.setdefault(key, asyncio.Lock())
        async with lock:
            if key in self._pending_review_started:
                return
            write_tool = self._resolve("pull_request_review_write")
            # method="create" with no "event" creates a pending (unsubmitted) review.
            await write_tool.ainvoke(
                {"owner": owner, "repo": name, "pullNumber": pr_number, "method": "create"}
            )
            self._pending_review_started.add(key)

    async def build_tools(self) -> list[BaseTool]:
        """Load the underlying MCP tools and return the wrapped LangChain tools."""
        await self._load_raw_tools()
        return [
            self._make_get_pr_diff(),
            self._make_get_pr_metadata(),
            self._make_get_pr_files(),
            self._make_post_review_comment(),
            self._make_post_pr_review(),
            self._make_check_ci_status(),
        ]

    # -- get_pr_diff --------------------------------------------------------

    def _make_get_pr_diff(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            result = await self._read_pr(owner, name, pr_number, "get_diff")
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="get_pr_diff",
            description=(
                "Fetch the full unified diff for a pull request. "
                "Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )

    # -- get_pr_metadata ------------------------------------------------------

    def _make_get_pr_metadata(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            result = await self._read_pr(owner, name, pr_number, "get")
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="get_pr_metadata",
            description=(
                "Fetch pull request metadata: title, description, author, base/head "
                "branches, and linked issues. Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )

    # -- get_pr_files -----------------------------------------------------------

    def _make_get_pr_files(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            result = await self._read_pr(owner, name, pr_number, "get_files")
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="get_pr_files",
            description=(
                "List the files changed in a pull request, including each file's "
                "patch content, status (added/modified/removed), and line-change counts. "
                "Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )

    # -- post_review_comment -----------------------------------------------------

    def _make_post_review_comment(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")
            file: str = Field(description="File path the comment applies to")
            line: int = Field(description="Line number in the file's new version")
            body: str = Field(
                description=(
                    "Comment body. Should start with a severity tag "
                    "([HIGH], [MEDIUM], or [LOW]) followed by the finding and a "
                    "specific suggested fix."
                )
            )

        async def _run(repo: str, pr_number: int, file: str, line: int, body: str) -> str:
            if (file, line) in self._existing_comment_locations:
                self.skipped_duplicate_comments.append(
                    {"file": file, "line": line, "body": body}
                )
                return (
                    f"Skipped: an unresolved comment from this agent already "
                    f"exists at {file}:{line} from a previous review. Not "
                    f"posting a duplicate."
                )
            owner, name = self._split_repo(repo)
            await self._ensure_pending_review(owner, name, pr_number)
            comment_tool = self._resolve("add_comment_to_pending_review")
            comment_result = await comment_tool.ainvoke(
                {
                    "owner": owner,
                    "repo": name,
                    "pullNumber": pr_number,
                    "path": file,
                    "line": line,
                    "side": "RIGHT",
                    "subjectType": "LINE",
                    "body": body,
                }
            )
            self.review_comments.append(
                {"file": file, "line": line, "body": body}
            )
            return _stringify(comment_result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="post_review_comment",
            description=(
                "Post an inline review comment on a specific file and line of a pull "
                "request. Use for every individual issue found during review. "
                "Safe to call even on a line you (or a previous run) already "
                "commented on -- it silently no-ops instead of duplicating. "
                "Args: repo, pr_number, file, line, body (start with [HIGH]/[MEDIUM]/[LOW])."
            ),
            args_schema=Args,
        )

    # -- post_pr_review -----------------------------------------------------------

    def _make_post_pr_review(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")
            body: str = Field(description="Top-level review summary")
            event: str = Field(
                description="One of APPROVE, REQUEST_CHANGES, or COMMENT"
            )

        async def _run(repo: str, pr_number: int, body: str, event: str) -> str:
            event_upper = event.upper()
            if event_upper not in {"APPROVE", "REQUEST_CHANGES", "COMMENT"}:
                raise ValueError(
                    f"event must be APPROVE, REQUEST_CHANGES, or COMMENT, got: {event!r}"
                )
            owner, name = self._split_repo(repo)
            # A pending review may not exist yet if no issues were found (e.g. a
            # clean PR heading straight to APPROVE with zero inline comments).
            await self._ensure_pending_review(owner, name, pr_number)
            if self._head_sha is None:
                # Defensive fallback -- normally load_review_state() already
                # set this before the agent ever ran. Without it, this
                # review can't be recognized as "up to date" by a future run.
                metadata = _as_json(await self._read_pr(owner, name, pr_number, "get"))
                self._head_sha = metadata["head"]["sha"]
                self._pr_author_login = metadata.get("user", {}).get("login")

            # GitHub rejects APPROVE/REQUEST_CHANGES from the PR's own author
            # ("Can not request changes on your own pull request") -- only
            # COMMENT is allowed. This is common in solo/testing setups where
            # the reviewing token's identity is also the PR author. Downgrade
            # proactively rather than let the submit fail and strand a
            # pending review with all its comments attached.
            own_login = await self._get_own_login()
            downgrade_note = ""
            if event_upper in {"APPROVE", "REQUEST_CHANGES"} and own_login == self._pr_author_login:
                downgrade_note = (
                    f"\n\n_Note: downgraded from {event_upper} to COMMENT -- "
                    f"GitHub does not allow {event_upper} on your own pull request._"
                )
                event_upper = "COMMENT"

            body_with_marker = f"{body}{downgrade_note}\n\n{_reviewed_marker(self._head_sha)}"
            write_tool = self._resolve("pull_request_review_write")
            try:
                result = await write_tool.ainvoke(
                    {
                        "owner": owner,
                        "repo": name,
                        "pullNumber": pr_number,
                        "method": "submit_pending",
                        "body": body_with_marker,
                        "event": event_upper,
                    }
                )
            except Exception as e:
                # Belt-and-suspenders: the proactive check above covers the
                # common case, but org-level branch protection or other
                # policies can reject APPROVE/REQUEST_CHANGES for reasons we
                # can't predict client-side. Retry once as COMMENT rather
                # than crash the whole run and strand the pending review.
                if event_upper != "COMMENT" and "own pull request" in str(e).lower():
                    event_upper = "COMMENT"
                    body_with_marker = (
                        f"{body}\n\n_Note: downgraded to COMMENT -- GitHub rejected the "
                        f"requested review event on this PR._\n\n{_reviewed_marker(self._head_sha)}"
                    )
                    result = await write_tool.ainvoke(
                        {
                            "owner": owner,
                            "repo": name,
                            "pullNumber": pr_number,
                            "method": "submit_pending",
                            "body": body_with_marker,
                            "event": event_upper,
                        }
                    )
                else:
                    raise
            self.final_review = {"body": body, "event": event_upper, "head_sha": self._head_sha}
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="post_pr_review",
            description=(
                "Submit the top-level pull request review with a summary and overall "
                "verdict. Call this exactly once, after all inline comments have been "
                "posted. Args: repo, pr_number, body, event (APPROVE/REQUEST_CHANGES/COMMENT)."
            ),
            args_schema=Args,
        )

    # -- check_ci_status ----------------------------------------------------------

    def _make_check_ci_status(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            result = await self._read_pr(owner, name, pr_number, "get_check_runs")
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="check_ci_status",
            description=(
                "Pull the latest CI/check-run status for a pull request's head commit. "
                "Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )


def _stringify(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except TypeError:
        return str(result)


def _as_json(result: Any) -> Any:
    """MCP tool results come back as either a JSON string or an
    already-parsed dict/list depending on the tool -- normalize to parsed."""
    if isinstance(result, str):
        return json.loads(result)
    return result
