"""
Splits a unified diff into per-file, per-hunk chunks so the review agent works
through manageable pieces of a PR instead of one giant diff blob, and filters
out files that aren't worth reviewing (locks, minified/generated bundles, etc).
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

DEFAULT_SKIP_PATTERNS = [
    "*.lock",
    "*.min.js",
    "*.min.css",
    "dist/*",
    "build/*",
    "node_modules/*",
    "vendor/*",
    "*.generated.*",
    "*.pb.go",
    "*_pb2.py",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "*.svg",
    "*.snap",
]

_DIFF_FILE_HEADER = re.compile(r"^diff --git a/(?P<a>.+?) b/(?P<b>.+)$")
_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,\d+)? \+(?P<new_start>\d+)(?:,\d+)? @@")


@dataclass
class Hunk:
    header: str
    lines: list[str] = field(default_factory=list)
    new_start_line: int = 0

    @property
    def content(self) -> str:
        return self.header + "\n" + "\n".join(self.lines)


@dataclass
class FileDiff:
    path: str
    old_path: str
    status: str  # "added" | "modified" | "removed" | "renamed"
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def is_trivial(self) -> bool:
        """True if every hunk is a pure whitespace / newline-only change."""
        if not self.hunks:
            return True
        for hunk in self.hunks:
            for line in hunk.lines:
                if not line or line[0] not in "+-":
                    continue
                if line[1:].strip():
                    return False
        return True

    @property
    def patch(self) -> str:
        return "\n".join(h.content for h in self.hunks)


def should_skip_file(path: str, skip_patterns: list[str] | None = None) -> bool:
    patterns = skip_patterns if skip_patterns is not None else DEFAULT_SKIP_PATTERNS
    return any(fnmatch.fnmatch(path, pattern) for pattern in patterns)


def parse_unified_diff(diff_text: str) -> list[FileDiff]:
    """Parse a full unified diff (as returned by the GitHub PR diff endpoint)
    into a list of FileDiff objects, each holding its own hunks."""
    files: list[FileDiff] = []
    current_file: FileDiff | None = None
    current_hunk: Hunk | None = None

    for raw_line in diff_text.splitlines():
        file_match = _DIFF_FILE_HEADER.match(raw_line)
        if file_match:
            if current_file is not None:
                if current_hunk is not None:
                    current_file.hunks.append(current_hunk)
                    current_hunk = None
                files.append(current_file)
            new_path = file_match.group("b")
            old_path = file_match.group("a")
            status = "modified"
            if old_path == "/dev/null":
                status = "added"
            elif new_path == "/dev/null":
                status = "removed"
            elif old_path != new_path:
                status = "renamed"
            current_file = FileDiff(path=new_path, old_path=old_path, status=status)
            continue

        if current_file is None:
            continue  # skip preamble before the first "diff --git" line

        if raw_line.startswith(("new file mode", "deleted file mode", "index ", "---", "+++")):
            continue

        hunk_match = _HUNK_HEADER.match(raw_line)
        if hunk_match:
            if current_hunk is not None:
                current_file.hunks.append(current_hunk)
            current_hunk = Hunk(
                header=raw_line,
                new_start_line=int(hunk_match.group("new_start")),
            )
            continue

        if current_hunk is not None:
            current_hunk.lines.append(raw_line)

    if current_file is not None:
        if current_hunk is not None:
            current_file.hunks.append(current_hunk)
        files.append(current_file)

    return files


def reviewable_files(
    diff_text: str,
    skip_patterns: list[str] | None = None,
    max_files: int | None = None,
) -> list[FileDiff]:
    """Parse a diff and return only the files worth sending to the model:
    not matching a skip pattern, and not a pure whitespace/newline change."""
    parsed = parse_unified_diff(diff_text)
    kept = [
        f
        for f in parsed
        if not should_skip_file(f.path, skip_patterns) and not f.is_trivial
    ]
    if max_files is not None:
        kept = kept[:max_files]
    return kept


def line_number_for_hunk_offset(hunk: Hunk, offset: int) -> int:
    """Map a 0-indexed line offset within a hunk's body to its actual line
    number in the new file version -- useful when the model needs to convert
    'the 3rd added line in this hunk' into a real line number for
    post_review_comment."""
    line_no = hunk.new_start_line
    for i, line in enumerate(hunk.lines):
        if i == offset:
            return line_no
        if line.startswith("+") or not line.startswith("-"):
            line_no += 1
    return line_no
