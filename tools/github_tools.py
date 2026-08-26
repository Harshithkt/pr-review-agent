"""LangChain Tool wrappers around the GitHub API.

Talks to GitHub directly over HTTPS -- REST for everything except one query
that REST cannot answer (see below). There is no MCP server in the loop: no
extra process to run, no extra endpoint to authorise, and no tool-name drift
between server versions to absorb.

Six LangChain tools are exposed to the agent, matching the review prompt's
contract:
    get_pr_diff, get_pr_metadata, get_pr_files, post_review_comment,
    post_pr_review, check_ci_status

GitHub endpoints used:
    GET  /user                                        own identity
    GET  /repos/{o}/{r}/pulls/{n}                     metadata (and .diff)
    GET  /repos/{o}/{r}/pulls/{n}/files               per-file patches
    GET  /repos/{o}/{r}/pulls/{n}/reviews             prior reviews (marker)
    GET  /repos/{o}/{r}/pulls/{n}/comments            prior inline comments
    GET  /repos/{o}/{r}/commits/{sha}/check-runs      CI state
    GET  /repos/{o}/{r}/commits/{sha}/status          legacy commit statuses
    POST /repos/{o}/{r}/pulls/{n}/reviews             the review + its comments
    POST /graphql                                     review-thread resolution

Why one GraphQL call: REST exposes inline review comments but not whether
their thread has been *resolved*, and "don't re-flag something already
resolved" is a behaviour worth keeping. That single field only exists on the
GraphQL API. It degrades gracefully -- if the query fails, every prior comment
by this agent is treated as still-open, which is the conservative direction.

Batching: inline findings are buffered in memory by post_review_comment and
sent as the `comments` array of a single "create review" call in
post_pr_review. One API call, one email to the PR author however many findings
there are, and -- unlike the pending-review flow -- no possibility of leaving a
half-built review stranded on the PR if the run dies midway.

Idempotency across re-reviews (see load_review_state()): the agent has no
local persistence (it runs as a stateless CI job), so "have I reviewed this
commit before, and did I already flag this file:line" is answered entirely
from GitHub's own API -- a marker embedded in the agent's last review body,
plus its unresolved review-comment threads.

Config enforcement lives here rather than in the prompt. Everything in
config/agent.yaml that constrains the review is applied in the tool layer,
*below* the model, so a finding that violates it is dropped even if the model
decides to ignore its instructions:
    github.api_url / auth_env   -> endpoint and credential for the connection
    sandbox.allowed_hosts       -> the API host must be on this list
    review_rules.skip_patterns  -> post_review_comment refuses matching files
    review_rules.severity_gate  -> post_pr_review escalates to REQUEST_CHANGES
The prompt is told about these rules too, but only so the model doesn't waste
iterations on work the tools would reject anyway.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from typing import Any, Optional
from urllib.parse import urlparse

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from tools.diff_parser import should_skip_file

DEFAULT_GITHUB_API_URL = "https://api.github.com"
DEFAULT_TOKEN_ENV = "GITHUB_PERSONAL_ACCESS_TOKEN"
DEFAULT_SEVERITY_GATE = "HIGH"

REQUEST_TIMEOUT = 30.0
MAX_PAGES = 20  # generous for a single PR; bounds a runaway pagination loop
PER_PAGE = 100

# Embedded in every submitted review body so a later run can tell whether the
# PR's head commit has already been reviewed, without any local storage.
REVIEWED_MARKER_PREFIX = "pr-review-agent: reviewed-commit="
_REVIEWED_MARKER_RE = re.compile(
    re.escape(REVIEWED_MARKER_PREFIX) + r"([0-9a-fA-F]{40})"
)

# Severity tags the prompt asks the model to prefix each finding with, ordered
# least to most severe so `severity_gate` can be compared as a threshold.
SEVERITY_RE = re.compile(r"\[(HIGH|MEDIUM|LOW)\]", re.IGNORECASE)
SEVERITY_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}

_UNRESOLVED_THREADS_QUERY = """
query($owner:String!, $repo:String!, $number:Int!, $after:String) {
  repository(owner:$owner, name:$repo) {
    pullRequest(number:$number) {
      reviewThreads(first:100, after:$after) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          comments(first:1) {
            nodes { path line author { login } }
          }
        }
      }
    }
  }
}
"""


def _reviewed_marker(head_sha: str) -> str:
    return f"<!-- {REVIEWED_MARKER_PREFIX}{head_sha} -->"


def parse_severity(body: str) -> str:
    """Severity tag at the start of a comment body, or 'UNSPECIFIED'."""
    match = SEVERITY_RE.search(body)
    return match.group(1).upper() if match else "UNSPECIFIED"


def github_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    """The `github:` block from agent.yaml, or {}."""
    block = (config or {}).get("github")
    return block if isinstance(block, dict) else {}


def github_token_env(config: Optional[dict[str, Any]]) -> str:
    """Which env var holds the GitHub token, per `github.auth_env`."""
    return github_config(config).get("auth_env") or DEFAULT_TOKEN_ENV


class GitHubAPIError(RuntimeError):
    """A non-2xx response from the GitHub API, with the body preserved."""

    def __init__(self, status_code: int, message: str, url: str):
        self.status_code = status_code
        self.url = url
        super().__init__(f"GitHub API {status_code} for {url}: {message}")


class GitHubToolkit:
    """Talks to the GitHub API and exposes the six review-agent tools."""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        api_url: Optional[str] = None,
        github_token: Optional[str] = None,
    ):
        config = config or {}
        gh_cfg = github_config(config)

        # Precedence: explicit argument > GITHUB_API_URL env (the documented
        # per-run override) > github.api_url in agent.yaml > public GitHub.
        self.api_url = (
            api_url
            or os.environ.get("GITHUB_API_URL")
            or gh_cfg.get("api_url")
            or DEFAULT_GITHUB_API_URL
        ).rstrip("/")

        token_env = github_token_env(config)
        self.github_token = github_token or os.environ.get(token_env)
        if not self.github_token:
            raise RuntimeError(
                f"{token_env} is not set. Create a token with 'repo' and "
                "'read:user' scopes and export it before running the agent."
            )

        # sandbox.allowed_hosts is not egress enforcement -- the container can
        # still reach the network. What it does guarantee is that *this agent*
        # only ever points itself at an approved endpoint, so a stray
        # GITHUB_API_URL can't quietly send the token somewhere else.
        allowed_hosts = (config.get("sandbox") or {}).get("allowed_hosts")
        if allowed_hosts:
            host = urlparse(self.api_url).hostname
            if host not in allowed_hosts:
                raise RuntimeError(
                    f"GitHub API host {host!r} (from {self.api_url}) is not in "
                    f"sandbox.allowed_hosts in agent.yaml: {sorted(allowed_hosts)}. "
                    "Add the host there or correct GITHUB_API_URL."
                )

        rules = config.get("review_rules") or {}
        # None (key absent) means "use diff_parser's built-in defaults"; an
        # explicit empty list means "skip nothing", so don't collapse them.
        self.skip_patterns: Optional[list[str]] = rules.get("skip_patterns")
        self.severity_gate = str(
            rules.get("severity_gate") or DEFAULT_SEVERITY_GATE
        ).upper()

        self._client = httpx.AsyncClient(
            base_url=self.api_url,
            timeout=REQUEST_TIMEOUT,
            headers={
                "Authorization": f"Bearer {self.github_token}",
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "pr-review-agent",
            },
        )

        # Inline findings, buffered until post_pr_review submits them together.
        # Guarded by a lock because the model routinely issues several
        # post_review_comment calls in one turn, run concurrently via
        # asyncio.gather -- without it, two appends can interleave with the
        # duplicate check and both get through.
        self.review_comments: list[dict[str, Any]] = []
        self._comment_lock = asyncio.Lock()

        self.final_review: Optional[dict[str, Any]] = None
        # Populated by load_review_state() -- idempotency state for re-reviews.
        self.skipped_duplicate_comments: list[dict[str, Any]] = []
        # Findings dropped because the file matches review_rules.skip_patterns.
        self.skipped_filtered_comments: list[dict[str, Any]] = []
        # Set by post_pr_review when severity_gate forced REQUEST_CHANGES.
        self.gate_escalated = False
        # Set when agent.py submitted the review the model failed to send.
        self.review_autosubmitted = False
        # False if GitHub rejected the inline anchors and the findings had to
        # be folded into the review body instead.
        self.inline_comments_attached = True

        self._own_login: Optional[str] = None
        self._head_sha: Optional[str] = None
        self._last_reviewed_sha: Optional[str] = None
        self._pr_author_login: Optional[str] = None
        self._existing_comment_locations: set[tuple[str, int]] = set()

    async def aclose(self) -> None:
        await self._client.aclose()

    # -- HTTP plumbing ------------------------------------------------------

    async def _request(
        self, method: str, path: str, **kwargs: Any
    ) -> httpx.Response:
        """One GitHub API call, retrying transient failures.

        Retries 5xx and 429 (rate limit / abuse detection) a couple of times
        with linear backoff. 4xx other than 429 is a real error and is raised
        immediately -- retrying a 404 or a 422 just wastes the run's budget.
        """
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = await self._client.request(method, path, **kwargs)
            except httpx.RequestError as e:  # DNS, TLS, connection reset, ...
                last_error = e
                if attempt == 2:
                    raise
                await asyncio.sleep(1.0 * (attempt + 1))
                continue

            if response.status_code < 400:
                return response
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                # Respect Retry-After when GitHub sends one.
                delay = float(response.headers.get("Retry-After") or 0) or (
                    2.0 * (attempt + 1)
                )
                await asyncio.sleep(min(delay, 30.0))
                continue
            raise GitHubAPIError(
                response.status_code,
                _error_message(response),
                str(response.request.url),
            )
        raise last_error or RuntimeError(f"GitHub request failed: {method} {path}")

    async def _get_json(self, path: str, params: Optional[dict] = None) -> Any:
        return (await self._request("GET", path, params=params)).json()

    async def _paginate(self, path: str, params: Optional[dict] = None) -> list[Any]:
        """Every page of a list endpoint, up to MAX_PAGES."""
        results: list[Any] = []
        for page in range(1, MAX_PAGES + 1):
            batch = await self._get_json(
                path, params={**(params or {}), "per_page": PER_PAGE, "page": page}
            )
            if not isinstance(batch, list):
                break
            results.extend(batch)
            if len(batch) < PER_PAGE:
                break
        return results

    async def _graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        response = await self._request(
            "POST", "/graphql", json={"query": query, "variables": variables}
        )
        payload = response.json()
        if payload.get("errors"):
            raise GitHubAPIError(
                200, json.dumps(payload["errors"])[:400], "/graphql"
            )
        return payload.get("data") or {}

    @staticmethod
    def _split_repo(repo: str) -> tuple[str, str]:
        if "/" not in repo:
            raise ValueError(f"repo must be in 'owner/name' form, got: {repo!r}")
        owner, name = repo.split("/", 1)
        return owner, name

    async def _get_own_login(self) -> str:
        if self._own_login is None:
            self._own_login = (await self._get_json("/user"))["login"]
        return self._own_login

    # -- pre-run state ------------------------------------------------------

    async def fetch_pr_diff(self, repo: str, pr_number: int) -> str:
        """The PR's unified diff, as a string.

        Public because agent.py needs the raw diff before the agent runs, to
        work out which files are actually reviewable."""
        owner, name = self._split_repo(repo)
        response = await self._request(
            "GET",
            f"/repos/{owner}/{name}/pulls/{pr_number}",
            headers={"Accept": "application/vnd.github.v3.diff"},
        )
        return response.text

    async def load_review_state(self, repo: str, pr_number: int) -> dict[str, Any]:
        """Fetch idempotency state for this PR from GitHub itself (no local
        storage): the current head commit SHA, the SHA this agent last
        reviewed (parsed from a marker in its own prior review body, if any),
        and the (file, line) locations that already have an unresolved
        comment thread from this agent -- so post_review_comment can skip
        re-flagging them and post_pr_review can skip a no-op re-review.

        Must be called before build_tools() is used (the tools it returns
        read the state this populates). Idempotent to call more than once."""
        owner, name = self._split_repo(repo)
        own_login = await self._get_own_login()

        metadata = await self._get_json(f"/repos/{owner}/{name}/pulls/{pr_number}")
        self._head_sha = metadata["head"]["sha"]
        self._pr_author_login = (metadata.get("user") or {}).get("login")

        reviews = await self._paginate(
            f"/repos/{owner}/{name}/pulls/{pr_number}/reviews"
        )
        own_reviews = [
            r
            for r in reviews
            if (r.get("user") or {}).get("login") == own_login and r.get("body")
        ]
        own_reviews.sort(key=lambda r: r.get("submitted_at") or "", reverse=True)
        self._last_reviewed_sha = None
        for review in own_reviews:
            match = _REVIEWED_MARKER_RE.search(review["body"])
            if match:
                self._last_reviewed_sha = match.group(1)
                break

        self._existing_comment_locations = await self._flagged_locations(
            owner, name, pr_number, own_login
        )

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

    async def _flagged_locations(
        self, owner: str, name: str, pr_number: int, own_login: str
    ) -> set[tuple[str, int]]:
        """(file, line) pairs this agent has an *unresolved* comment thread on.

        Thread resolution is GraphQL-only. If that call fails for any reason,
        fall back to REST and treat every prior comment as still open -- the
        conservative direction, since the cost is staying quiet about
        something already addressed rather than posting a duplicate."""
        try:
            return await self._unresolved_locations_graphql(
                owner, name, pr_number, own_login
            )
        except Exception as e:
            print(
                f"WARNING: could not read review-thread resolution via GraphQL "
                f"({type(e).__name__}: {e}); falling back to REST and treating "
                "all prior comments from this agent as unresolved.",
                file=sys.stderr,
            )

        locations: set[tuple[str, int]] = set()
        comments = await self._paginate(
            f"/repos/{owner}/{name}/pulls/{pr_number}/comments"
        )
        for comment in comments:
            if (comment.get("user") or {}).get("login") != own_login:
                continue
            line = comment.get("line")
            path = comment.get("path")
            if path and line is not None:
                locations.add((path, line))
        return locations

    async def _unresolved_locations_graphql(
        self, owner: str, name: str, pr_number: int, own_login: str
    ) -> set[tuple[str, int]]:
        locations: set[tuple[str, int]] = set()
        after: Optional[str] = None
        for _ in range(MAX_PAGES):
            data = await self._graphql(
                _UNRESOLVED_THREADS_QUERY,
                {"owner": owner, "repo": name, "number": pr_number, "after": after},
            )
            threads = (
                ((data.get("repository") or {}).get("pullRequest") or {}).get(
                    "reviewThreads"
                )
                or {}
            )
            for thread in threads.get("nodes") or []:
                if thread.get("isResolved"):
                    continue
                # Only the thread's first comment identifies its author and
                # anchor; replies inherit the location.
                for comment in (thread.get("comments") or {}).get("nodes") or []:
                    if (comment.get("author") or {}).get("login") == own_login:
                        path, line = comment.get("path"), comment.get("line")
                        if path and line is not None:
                            locations.add((path, line))
                    break
            page_info = threads.get("pageInfo") or {}
            if not page_info.get("hasNextPage"):
                break
            after = page_info.get("endCursor")
        return locations

    # -- tools ---------------------------------------------------------------

    # -- resilience -----------------------------------------------------------

    @staticmethod
    def _on_validation_error(error: Exception) -> str:
        """Malformed tool arguments must not end the run.

        AgentExecutor's handle_parsing_errors only covers the model's *output*
        parsing; a tool whose arguments fail pydantic validation raises
        straight through the executor and kills the review. That is
        catastrophic here because findings are buffered until post_pr_review --
        one bad call and every finding made so far is discarded. Hand the model
        the error instead so it can reissue the call correctly."""
        return (
            f"Tool call rejected -- invalid arguments: {error}\n"
            "Reissue the call with every required argument present. "
            "post_review_comment requires all five of: repo, pr_number, file, "
            "line, body. 'file' is the path from the diff (for example "
            "'src/app.js') and must be supplied on every single call, even "
            "when several comments target the same file."
        )

    @staticmethod
    def _on_tool_error(error: Exception) -> str:
        """One failing API call should not discard the whole review either.

        Reported on stderr as well as to the model, so a transient failure is
        visible to whoever is reading the CI log rather than silently absorbed."""
        message = f"{type(error).__name__}: {error}"
        print(f"WARNING: tool call failed -- {message}", file=sys.stderr)
        return (
            f"Tool call failed: {message}\n"
            "Do not retry more than once. If it keeps failing, continue the "
            "review and submit what you have with post_pr_review."
        )

    async def build_tools(self) -> list[BaseTool]:
        """The six LangChain tools handed to the agent."""
        tools = [
            self._make_get_pr_diff(),
            self._make_get_pr_metadata(),
            self._make_get_pr_files(),
            self._make_post_review_comment(),
            self._make_post_pr_review(),
            self._make_check_ci_status(),
        ]
        for tool in tools:
            tool.handle_validation_error = self._on_validation_error
            tool.handle_tool_error = self._on_tool_error
        return tools

    def _make_get_pr_diff(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            return await self.fetch_pr_diff(repo, pr_number)

        return StructuredTool.from_function(
            coroutine=_run,
            name="get_pr_diff",
            description=(
                "Fetch the full unified diff for a pull request. "
                "Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )

    def _make_get_pr_metadata(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            pr = await self._get_json(f"/repos/{owner}/{name}/pulls/{pr_number}")
            # Trimmed rather than passed through: the raw PR object is several
            # KB of URLs and permission flags the reviewer has no use for.
            return _stringify(
                {
                    "number": pr.get("number"),
                    "title": pr.get("title"),
                    "body": pr.get("body"),
                    "state": pr.get("state"),
                    "draft": pr.get("draft"),
                    "author": (pr.get("user") or {}).get("login"),
                    "base_branch": (pr.get("base") or {}).get("ref"),
                    "head_branch": (pr.get("head") or {}).get("ref"),
                    "head_sha": (pr.get("head") or {}).get("sha"),
                    "labels": [lbl.get("name") for lbl in pr.get("labels") or []],
                    "changed_files": pr.get("changed_files"),
                    "additions": pr.get("additions"),
                    "deletions": pr.get("deletions"),
                    "mergeable_state": pr.get("mergeable_state"),
                    "url": pr.get("html_url"),
                }
            )

        return StructuredTool.from_function(
            coroutine=_run,
            name="get_pr_metadata",
            description=(
                "Fetch pull request metadata: title, description, author, base/head "
                "branches, and labels. Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )

    def _make_get_pr_files(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            files = await self._paginate(
                f"/repos/{owner}/{name}/pulls/{pr_number}/files"
            )
            return _stringify(
                [
                    {
                        "filename": f.get("filename"),
                        "status": f.get("status"),
                        "additions": f.get("additions"),
                        "deletions": f.get("deletions"),
                        "changes": f.get("changes"),
                        "patch": f.get("patch"),
                    }
                    for f in files
                ]
            )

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
            # review_rules.skip_patterns enforced here rather than trusted to
            # the prompt: the model is told which files are in scope, but a
            # comment on a lockfile or generated bundle is dropped regardless.
            if should_skip_file(file, self.skip_patterns):
                self.skipped_filtered_comments.append(
                    {"file": file, "line": line, "body": body}
                )
                return (
                    f"Skipped: {file} matches review_rules.skip_patterns in "
                    f"agent.yaml (generated, vendored or lockfile). Not posted. "
                    f"Do not comment on this file again -- review the files "
                    f"listed as in scope instead."
                )
            if (file, line) in self._existing_comment_locations:
                self.skipped_duplicate_comments.append(
                    {"file": file, "line": line, "body": body}
                )
                return (
                    f"Skipped: an unresolved comment from this agent already "
                    f"exists at {file}:{line} from a previous review. Not "
                    f"posting a duplicate."
                )

            async with self._comment_lock:
                if any(
                    c["file"] == file and c["line"] == line
                    for c in self.review_comments
                ):
                    return (
                        f"Skipped: you already recorded a comment at {file}:{line} "
                        f"during this review."
                    )
                self.review_comments.append(
                    {"file": file, "line": line, "body": body}
                )
                position = len(self.review_comments)
            return (
                f"Recorded finding {position} at {file}:{line}. It is posted to "
                f"GitHub when you call post_pr_review, which sends every finding "
                f"as one review."
            )

        return StructuredTool.from_function(
            coroutine=_run,
            name="post_review_comment",
            description=(
                "Record an inline review comment on a specific file and line of a "
                "pull request. Use for every individual issue found during review. "
                "Comments are sent to GitHub together when you call post_pr_review, "
                "so the author gets one notification rather than one per finding. "
                "Safe to call on a line you (or a previous run) already commented "
                "on -- it silently no-ops instead of duplicating. Comments on files "
                "excluded by the configured skip patterns are rejected. "
                "Args: repo, pr_number, file, line, body (start with [HIGH]/[MEDIUM]/[LOW])."
            ),
            args_schema=Args,
        )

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

            if self._head_sha is None:
                # Defensive fallback -- normally load_review_state() already
                # set this before the agent ever ran. Without it, this
                # review can't be recognized as "up to date" by a future run.
                metadata = await self._get_json(
                    f"/repos/{owner}/{name}/pulls/{pr_number}"
                )
                self._head_sha = metadata["head"]["sha"]
                self._pr_author_login = (metadata.get("user") or {}).get("login")

            # review_rules.severity_gate enforced here, not in the prompt: if
            # any finding actually recorded this run is at or above the gate,
            # the verdict becomes REQUEST_CHANGES whatever the model asked for.
            # Ordered before the self-author check below, so that downgrade
            # still wins when GitHub refuses REQUEST_CHANGES outright.
            notes = ""
            gate_rank = SEVERITY_ORDER.get(self.severity_gate)
            if gate_rank is not None and event_upper != "REQUEST_CHANGES":
                worst = max(
                    (
                        SEVERITY_ORDER.get(parse_severity(c["body"]), -1)
                        for c in self.review_comments
                    ),
                    default=-1,
                )
                if worst >= gate_rank:
                    self.gate_escalated = True
                    notes += (
                        f"\n\n_Note: escalated from {event_upper} to REQUEST_CHANGES -- "
                        f"at least one finding is at or above the configured severity "
                        f"gate ({self.severity_gate}) in config/agent.yaml._"
                    )
                    event_upper = "REQUEST_CHANGES"

            # GitHub rejects APPROVE/REQUEST_CHANGES from the PR's own author
            # ("Can not request changes on your own pull request") -- only
            # COMMENT is allowed. This is common in solo/testing setups where
            # the reviewing token's identity is also the PR author. Downgrade
            # proactively rather than let the submit fail.
            own_login = await self._get_own_login()
            if (
                event_upper in {"APPROVE", "REQUEST_CHANGES"}
                and own_login == self._pr_author_login
            ):
                notes += (
                    f"\n\n_Note: downgraded from {event_upper} to COMMENT -- "
                    f"GitHub does not allow {event_upper} on your own pull request._"
                )
                event_upper = "COMMENT"

            result, event_upper = await self._submit_review(
                owner, name, pr_number, body, event_upper, notes
            )
            self.final_review = {
                "body": body,
                "event": event_upper,
                "head_sha": self._head_sha,
                "inline_comments_attached": self.inline_comments_attached,
            }
            return _stringify(result)

        return StructuredTool.from_function(
            coroutine=_run,
            name="post_pr_review",
            description=(
                "Submit the pull request review: the summary, the overall verdict, "
                "and every inline comment recorded so far, in a single request. "
                "Call this exactly once, after all inline comments have been "
                "recorded -- nothing you recorded is visible on GitHub until you "
                "do. If any finding meets the configured severity gate, the verdict "
                "is escalated to REQUEST_CHANGES automatically. "
                "Args: repo, pr_number, body, event (APPROVE/REQUEST_CHANGES/COMMENT)."
            ),
            args_schema=Args,
        )

    async def _submit_review(
        self,
        owner: str,
        name: str,
        pr_number: int,
        body: str,
        event: str,
        notes: str,
    ) -> tuple[Any, str]:
        """POST the review, degrading rather than failing.

        Two fallbacks, in order: drop to COMMENT if GitHub refuses the event
        (org policy can reject what the proactive author check can't predict),
        then drop the inline anchors if GitHub rejects them -- a line the model
        chose may not be part of the diff, and GitHub rejects the whole review
        for one bad anchor. Findings move into the review body rather than
        being lost."""
        path = f"/repos/{owner}/{name}/pulls/{pr_number}/reviews"
        marker = _reviewed_marker(self._head_sha or "")
        comments = [
            {
                "path": c["file"],
                "line": c["line"],
                "side": "RIGHT",
                "body": c["body"],
            }
            for c in self.review_comments
        ]

        def payload(event_name: str, extra_notes: str, with_comments: bool) -> dict:
            data: dict[str, Any] = {
                "body": f"{body}{extra_notes}\n\n{marker}",
                "event": event_name,
            }
            if with_comments and comments:
                data["comments"] = comments
            return data

        try:
            response = await self._request(
                "POST", path, json=payload(event, notes, True)
            )
            return response.json(), event
        except GitHubAPIError as e:
            first_error = e

        if event != "COMMENT" and "own pull request" in str(first_error).lower():
            notes += (
                "\n\n_Note: downgraded to COMMENT -- GitHub rejected the "
                "requested review event on this PR._"
            )
            event = "COMMENT"
            try:
                response = await self._request(
                    "POST", path, json=payload(event, notes, True)
                )
                return response.json(), event
            except GitHubAPIError as e:
                first_error = e

        if comments:
            self.inline_comments_attached = False
            notes += (
                "\n\n_Note: GitHub rejected the inline comment anchors "
                f"({first_error}). The findings are listed below instead._\n\n"
                + _render_findings(self.review_comments)
            )
            response = await self._request(
                "POST", path, json=payload(event, notes, False)
            )
            return response.json(), event

        raise first_error

    def _make_check_ci_status(self) -> BaseTool:
        class Args(BaseModel):
            repo: str = Field(description="Repository in 'owner/name' form")
            pr_number: int = Field(description="Pull request number")

        async def _run(repo: str, pr_number: int) -> str:
            owner, name = self._split_repo(repo)
            head_sha = self._head_sha
            if head_sha is None:
                pr = await self._get_json(f"/repos/{owner}/{name}/pulls/{pr_number}")
                head_sha = pr["head"]["sha"]

            check_runs = await self._get_json(
                f"/repos/{owner}/{name}/commits/{head_sha}/check-runs",
                params={"per_page": PER_PAGE},
            )
            # Older integrations report through the Statuses API instead of
            # Check Runs, so a PR can look "green with no checks" if only one
            # of the two is consulted.
            combined = await self._get_json(
                f"/repos/{owner}/{name}/commits/{head_sha}/status"
            )
            return _stringify(
                {
                    "head_sha": head_sha,
                    "combined_state": combined.get("state"),
                    "check_runs": [
                        {
                            "name": run.get("name"),
                            "status": run.get("status"),
                            "conclusion": run.get("conclusion"),
                        }
                        for run in check_runs.get("check_runs") or []
                    ],
                    "statuses": [
                        {
                            "context": s.get("context"),
                            "state": s.get("state"),
                        }
                        for s in combined.get("statuses") or []
                    ],
                }
            )

        return StructuredTool.from_function(
            coroutine=_run,
            name="check_ci_status",
            description=(
                "Pull the latest CI/check-run status for a pull request's head commit. "
                "Args: repo ('owner/name'), pr_number (int)."
            ),
            args_schema=Args,
        )


def _render_findings(comments: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- `{c['file']}:{c['line']}` — {c['body']}" for c in comments
    )


def _error_message(response: httpx.Response) -> str:
    """The most useful line from a GitHub error body."""
    try:
        payload = response.json()
    except ValueError:
        return response.text[:400]
    message = payload.get("message", "")
    errors = payload.get("errors")
    if errors:
        message = f"{message} ({json.dumps(errors)[:300]})"
    return message or response.text[:400]


def _stringify(result: Any) -> str:
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except TypeError:
        return str(result)
