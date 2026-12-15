"""Versioned prompt files with content hashes (ISS-004).

Prompts live under a root directory as ``<name>/v<N>.txt``. Saving without
an explicit version appends the next integer version, so a prompt's content
hash in a run record always identifies exactly one immutable file.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


def content_hash(text: str) -> str:
    """SHA-256[:16] of the exact prompt text (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class PromptRecord(BaseModel):
    """Pointer to one immutable prompt file version."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(..., description="Prompt name (directory under the prompt root).")
    version: int = Field(..., ge=1, description="Integer version of this prompt file.")
    path: str = Field(..., description="Path of the versioned prompt file.")
    content_hash: str = Field(..., description="SHA-256[:16] of the prompt text.")
    text: str = Field(..., description="Exact prompt text stored in the file.")


class PromptStore:
    """Versioned, content-addressed prompt file store."""

    def __init__(self, root: Path | str = "prompts") -> None:
        self.root = Path(root)

    def _check_name(self, name: str) -> None:
        if not name or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"Invalid prompt name: {name!r}")

    def _versions(self, name: str) -> list[int]:
        directory = self.root / name
        if not directory.exists():
            return []
        versions = []
        for path in directory.glob("v*.txt"):
            try:
                versions.append(int(path.stem[1:]))
            except ValueError:
                continue
        return versions

    def save(self, name: str, text: str, version: int | None = None) -> PromptRecord:
        """Store ``text`` as a new version (auto-incremented if not given)."""
        self._check_name(name)
        if version is None:
            existing = self._versions(name)
            version = max(existing) + 1 if existing else 1
        elif version in self._versions(name):
            raise ValueError(f"Prompt {name!r} v{version} already exists; versions are immutable.")
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"v{version}.txt"
        path.write_text(text, encoding="utf-8")
        return PromptRecord(
            name=name, version=version, path=str(path), content_hash=content_hash(text), text=text
        )

    def load(self, name: str, version: int | None = None) -> PromptRecord:
        """Load a prompt version (latest when ``version`` is not given)."""
        self._check_name(name)
        versions = self._versions(name)
        if not versions:
            raise FileNotFoundError(f"No prompt named {name!r} under {self.root}")
        resolved = version if version is not None else max(versions)
        path = self.root / name / f"v{resolved}.txt"
        text = path.read_text(encoding="utf-8")
        return PromptRecord(
            name=name, version=resolved, path=str(path), content_hash=content_hash(text), text=text
        )
