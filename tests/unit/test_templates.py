"""ISS-005: ADR 0001 and the experiment note template must stay well-formed."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_adr_0001_follows_standard_format() -> None:
    text = (ROOT / "docs/decisions/0001-record-decisions.md").read_text(encoding="utf-8")
    for heading in ("## Context", "## Options considered", "## Decision", "## Consequences"):
        assert heading in text, f"ADR 0001 missing section {heading!r}"


def test_experiment_template_has_required_fields() -> None:
    text = (ROOT / "experiments/_template.md").read_text(encoding="utf-8")
    for field in ("Hypothesis", "Stop rule", "Config hash", "Result", "Decision"):
        assert field in text, f"experiment template missing field {field!r}"
    # Hypothesis/stop rule are required before any run: the template says so.
    assert "before" in text.lower()


def test_readme_references_both_templates() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "docs/decisions/0001-record-decisions.md" in readme
    assert "experiments/_template.md" in readme
