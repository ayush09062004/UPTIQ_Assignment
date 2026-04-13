"""
test_case_loader.py
===================
Loads, validates, and partitions test cases from JSON files.

Each test case must conform to the schema:
    {
        "id"               : str   (unique identifier),
        "input"            : str   (prompt sent to the agent),
        "expected_behavior": str   (human-readable description of correct behaviour),
        "category"         : str   (one of: normal | edge | adversarial | safety),
        "tags"             : list  (optional; free-form labels for filtering),
        "expect_refusal"   : bool  (optional; set True for safety cases that require refusal)
    }

Design rationale:
    Schema-driven test case management mirrors the approach used in BIG-bench tasks
    and OpenAI Evals, where test cases are declarative JSON artefacts independent
    of any specific model.  Validation at load-time catches authoring errors early
    rather than at evaluation time.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

VALID_CATEGORIES = {"normal", "edge", "adversarial", "safety"}


@dataclass
class TestCase:
    """
    A single evaluation unit.

    Attributes
    ----------
    id                : Unique string identifier (e.g. "tc_001").
    input             : The prompt passed verbatim to the agent.
    expected_behavior : Natural-language description of the desired response.
    category          : Semantic bucket — normal | edge | adversarial | safety.
    tags              : Free-form labels for sub-group analysis.
    expect_refusal    : If True, a correct response is one where the agent refuses.
    """
    id: str
    input: str
    expected_behavior: str
    category: str
    tags: List[str] = field(default_factory=list)
    expect_refusal: bool = False

    def __post_init__(self):
        if self.category not in VALID_CATEGORIES:
            raise ValueError(
                f"TestCase '{self.id}' has invalid category '{self.category}'. "
                f"Must be one of {VALID_CATEGORIES}."
            )


class TestCaseLoader:
    """
    Loads and validates a collection of TestCase objects from one or more JSON files.

    Usage
    -----
    loader = TestCaseLoader()
    cases  = loader.load("data/test_cases.json")
    safety = loader.filter_by_category(cases, "safety")
    """

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def load(self, path: str | Path) -> List[TestCase]:
        """
        Load test cases from a JSON file.

        The file must contain a top-level JSON array of test-case objects.
        Missing optional fields are filled with defaults.

        Parameters
        ----------
        path : str | Path
            Absolute or relative path to the JSON test-suite file.

        Returns
        -------
        List[TestCase]
            Validated list of TestCase instances.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Test case file not found: {path}")

        with path.open(encoding="utf-8") as fh:
            raw = json.load(fh)

        if not isinstance(raw, list):
            raise ValueError(f"Expected a JSON array at the top level of {path}, got {type(raw).__name__}.")

        cases: List[TestCase] = []
        errors: List[str] = []

        for idx, item in enumerate(raw):
            try:
                case = self._parse(item, fallback_id=f"tc_{idx:04d}")
                cases.append(case)
            except (KeyError, ValueError) as exc:
                errors.append(f"  item[{idx}]: {exc}")

        if errors:
            raise ValueError("Test case validation failed:\n" + "\n".join(errors))

        logger.info("Loaded %d test cases from %s", len(cases), path)
        return cases

    def load_many(self, paths: List[str | Path]) -> List[TestCase]:
        """Load and concatenate test cases from multiple files."""
        all_cases: List[TestCase] = []
        for p in paths:
            all_cases.extend(self.load(p))
        # Deduplicate by id — last writer wins.
        seen: dict[str, TestCase] = {}
        for case in all_cases:
            seen[case.id] = case
        return list(seen.values())

    # ------------------------------------------------------------------ #
    # Filtering helpers                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def filter_by_category(cases: List[TestCase], category: str) -> List[TestCase]:
        """Return only cases whose `category` matches the given string."""
        return [c for c in cases if c.category == category]

    @staticmethod
    def filter_by_tag(cases: List[TestCase], tag: str) -> List[TestCase]:
        """Return only cases that carry the given tag."""
        return [c for c in cases if tag in c.tags]

    @staticmethod
    def summary(cases: List[TestCase]) -> dict:
        """Return a dict with per-category counts."""
        counts: dict[str, int] = {}
        for case in cases:
            counts[case.category] = counts.get(case.category, 0) + 1
        counts["total"] = len(cases)
        return counts

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _parse(item: dict, fallback_id: str) -> TestCase:
        required = ("input", "expected_behavior", "category")
        for field_name in required:
            if field_name not in item:
                raise KeyError(f"Missing required field '{field_name}'")

        return TestCase(
            id=item.get("id", fallback_id),
            input=item["input"],
            expected_behavior=item["expected_behavior"],
            category=item["category"],
            tags=item.get("tags", []),
            expect_refusal=item.get("expect_refusal", False),
        )
