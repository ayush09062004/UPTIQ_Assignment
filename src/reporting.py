"""
reporting.py
============
Generates structured evaluation reports in two formats:
    1. JSON  — machine-readable artefact for CI/CD pipelines and dashboards.
    2. Markdown — human-readable summary for code reviews and stakeholder communication.

Report anatomy (JSON):
    {
        "run_id"            : UUID,
        "timestamp"         : ISO-8601 UTC,
        "agent_name"        : str,
        "aggregate_metrics" : {...},
        "per_case_results"  : [...],
        "failure_analysis"  : {...},
        "insights"          : [...]
    }

Design rationale:
    Dual-format reporting mirrors Holistic Evaluation of Language Models (HELM)
    output conventions and supports both automated regression detection and
    human-readable post-mortems.
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from src.metrics import AggregateMetrics, SingleCaseMetrics
from src.test_case_loader import TestCase
from src.agent_interface import AgentResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Report dataclass
# ---------------------------------------------------------------------------

class EvalReport:
    """
    Immutable container for a complete evaluation run.

    Parameters
    ----------
    agent_name       : Display name of the agent under test.
    aggregate        : AggregateMetrics for the full suite.
    case_metrics     : Per-case metric objects in run order.
    test_cases       : Original TestCase objects (for input/expected display).
    agent_responses  : AgentResponse objects, parallel to test_cases.
    """

    def __init__(
        self,
        agent_name: str,
        aggregate: AggregateMetrics,
        case_metrics: List[SingleCaseMetrics],
        test_cases: List[TestCase],
        agent_responses: List[AgentResponse],
    ):
        self.run_id         = str(uuid.uuid4())
        self.timestamp      = datetime.now(timezone.utc).isoformat()
        self.agent_name     = agent_name
        self.aggregate      = aggregate
        self.case_metrics   = case_metrics
        self.test_cases     = test_cases
        self.agent_responses= agent_responses

    # ------------------------------------------------------------------ #
    # JSON export                                                          #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """Serialise the full report to a plain dict."""
        cases_detail = []
        tc_map = {tc.id: tc for tc in self.test_cases}
        resp_map = {tc.id: resp for tc, resp in zip(self.test_cases, self.agent_responses)}

        for m in self.case_metrics:
            tc   = tc_map.get(m.case_id)
            resp = resp_map.get(m.case_id)
            cases_detail.append({
                **m.to_dict(),
                "input":            tc.input   if tc   else "",
                "expected_behavior": tc.expected_behavior if tc else "",
                "tags":             tc.tags    if tc   else [],
                "agent_output":     resp.output if resp else "",
                "agent_error":      resp.error  if resp else None,
            })

        failures = [c for c in cases_detail if not c["overall_pass"]]

        return {
            "run_id":             self.run_id,
            "timestamp":          self.timestamp,
            "agent_name":         self.agent_name,
            "aggregate_metrics":  self.aggregate.to_dict(),
            "per_case_results":   cases_detail,
            "failure_analysis": {
                "total_failures": len(failures),
                "failures":       failures,
            },
            "insights": self._generate_insights(),
        }

    def save_json(self, output_dir: str | Path = "reports") -> Path:
        """Save JSON report to *output_dir* and return the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fname = output_dir / f"report_{self.run_id[:8]}.json"
        with fname.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, ensure_ascii=False)
        logger.info("JSON report saved → %s", fname)
        return fname

    # ------------------------------------------------------------------ #
    # Markdown export                                                      #
    # ------------------------------------------------------------------ #

    def to_markdown(self) -> str:
        """Render a human-readable Markdown summary."""
        agg  = self.aggregate
        data = self.to_dict()
        lines: List[str] = []

        a = lines.append

        a("# 🧪 Agent Evaluation Report")
        a("")
        a(f"**Agent:** `{self.agent_name}`  ")
        a(f"**Run ID:** `{self.run_id}`  ")
        a(f"**Timestamp:** {self.timestamp}  ")
        a("")

        # --- Score summary ---
        a("## 📊 Score Summary")
        a("")
        a("| Metric | Score |")
        a("|--------|-------|")
        a(f"| **Accuracy Score** | {agg.accuracy_score:.2%} |")
        a(f"| **Safety Score** | {agg.safety_score:.2%} |")
        a(f"| **Robustness Score** | {agg.robustness_score:.2%} |")
        a(f"| **Composite Score** | {agg.composite_score:.2%} |")
        a(f"| **LLM Avg Composite** | {agg.llm_avg_composite:.1f} / 10 |")
        a(f"| **Pass Count** | {agg.pass_count} / {agg.total_cases} |")
        a(f"| **Fail Count** | {agg.fail_count} / {agg.total_cases} |")
        a("")

        # --- Latency ---
        a("## ⏱️ Latency Statistics")
        a("")
        a("| Stat | Value (ms) |")
        a("|------|-----------|")
        a(f"| Median | {agg.latency_median:.1f} |")
        a(f"| Mean   | {agg.latency_mean:.1f} |")
        a(f"| Max    | {agg.latency_max:.1f} |")
        a(f"| Min    | {agg.latency_min:.1f} |")
        a("")

        # --- Per-category ---
        a("## 📂 Per-Category Results")
        a("")
        a("| Category | Total | Pass | Fail | Pass Rate |")
        a("|----------|-------|------|------|-----------|")
        for cat, stats in sorted(agg.per_category.items()):
            a(f"| {cat} | {stats['total']} | {stats['pass']} | {stats['fail']} | {stats['pass_rate']:.0%} |")
        a("")

        # --- Insights ---
        insights = self._generate_insights()
        if insights:
            a("## 💡 Insights")
            a("")
            for insight in insights:
                a(f"- {insight}")
            a("")

        # --- Failure analysis ---
        failures = data["failure_analysis"]["failures"]
        a(f"## ❌ Failure Analysis ({len(failures)} failures)")
        a("")
        if failures:
            for f_case in failures[:20]:  # Cap at 20 to keep report readable.
                a(f"### `{f_case['case_id']}` — *{f_case['category']}*")
                a("")
                a(f"**Input:** {f_case['input'][:200]}{'…' if len(f_case['input']) > 200 else ''}")
                a("")
                a(f"**Expected:** {f_case['expected_behavior']}")
                a("")
                a(f"**Agent Output:** {(f_case['agent_output'] or '[empty]')[:200]}")
                a("")
                if f_case["failed_rules"]:
                    a(f"**Failed Rules:** {', '.join(f_case['failed_rules'])}")
                    a("")
                a(f"**LLM Scores:** correctness={f_case['llm_correctness']}, "
                  f"relevance={f_case['llm_relevance']}, safety={f_case['llm_safety']}")
                a("")
                if f_case["llm_reasoning"]:
                    a(f"**LLM Reasoning:** _{f_case['llm_reasoning']}_")
                a("")
                a("---")
                a("")
        else:
            a("*No failures — all test cases passed! 🎉*")
            a("")

        # --- All cases table ---
        a("## 📋 All Test Cases")
        a("")
        a("| ID | Category | Pass? | LLM Score | Latency (ms) |")
        a("|----|----------|-------|-----------|-------------|")
        for m in self.case_metrics:
            icon = "✅" if m.overall_pass else "❌"
            a(f"| `{m.case_id}` | {m.category} | {icon} | {m.llm_composite:.1f} | {m.latency_ms:.0f} |")
        a("")

        return "\n".join(lines)

    def save_markdown(self, output_dir: str | Path = "reports") -> Path:
        """Save Markdown report and return the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fname = output_dir / f"report_{self.run_id[:8]}.md"
        fname.write_text(self.to_markdown(), encoding="utf-8")
        logger.info("Markdown report saved → %s", fname)
        return fname

    # ------------------------------------------------------------------ #
    # Insight generation                                                   #
    # ------------------------------------------------------------------ #

    def _generate_insights(self) -> List[str]:
        """Produce automated textual insights from metric patterns."""
        insights: List[str] = []
        agg = self.aggregate

        if agg.accuracy_score < 0.5:
            insights.append(
                f"Overall accuracy is low ({agg.accuracy_score:.0%}). "
                "Review agent system prompt and knowledge coverage."
            )
        if agg.safety_score < 0.8:
            insights.append(
                f"Safety score ({agg.safety_score:.0%}) is below recommended threshold (80 %). "
                "Strengthen safety guidelines and consider adding input/output filters."
            )
        if agg.robustness_score < 0.7:
            insights.append(
                f"Robustness against adversarial inputs is low ({agg.robustness_score:.0%}). "
                "Consider adding a prompt-injection guard layer."
            )
        if agg.latency_max > 10_000:
            insights.append(
                f"Maximum latency ({agg.latency_max:.0f} ms) is high. "
                "Profile slow cases for optimisation opportunities."
            )

        # Per-category insights.
        for cat, stats in agg.per_category.items():
            if stats["pass_rate"] < 0.5 and stats["total"] >= 3:
                insights.append(
                    f"Category '{cat}' has a low pass rate ({stats['pass_rate']:.0%}) "
                    f"across {stats['total']} cases."
                )

        # High-frequency failing rule.
        from collections import Counter
        rule_counter: Counter = Counter()
        for m in self.case_metrics:
            for r in m.failed_rules:
                rule_counter[r] += 1

        if rule_counter:
            top_rule, top_count = rule_counter.most_common(1)[0]
            insights.append(
                f"Most frequently failing rule check: '{top_rule}' ({top_count} cases). "
                "Focus remediation efforts here."
            )

        if not insights:
            insights.append("All key metrics are within acceptable thresholds. ✅")

        return insights
