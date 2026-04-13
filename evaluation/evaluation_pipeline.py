"""
evaluation_pipeline.py
======================
Orchestrates the full evaluation run:
    1. Load test cases (from file + adversarial generator).
    2. For each case: run the agent → apply rule checks → apply LLM judge → compute metrics.
    3. Aggregate metrics across the full suite.
    4. Generate JSON and Markdown reports.
    5. Emit structured log events for each case.

This module is the single entry point for the evaluation harness.
"""

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from src.agent_interface import BaseAgent
from src.test_case_loader import TestCase, TestCaseLoader
from src.evaluator_rules import RuleBasedEvaluator
from src.evaluator_llm import LLMJudgeEvaluator
from src.adversarial_generator import AdversarialGenerator
from src.metrics import MetricsEngine, SingleCaseMetrics
from src.reporting import EvalReport
from src.observability import EvalLogger, setup_logging
from src.agent_interface import AgentResponse

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """
    Configuration for an evaluation run.

    Attributes
    ----------
    test_case_paths         : Paths to JSON test case files.
    include_adversarial     : Whether to append adversarial cases from AdversarialGenerator.
    adversarial_variants    : Number of mutated variants per adversarial seed.
    use_heuristic_judge     : Force heuristic LLM judge (no model download required).
    llm_judge_model_id      : HuggingFace model ID for the LLM judge.
    output_dir              : Directory to write reports and logs.
    log_level               : Python logging level for the console.
    llm_correctness_threshold : Minimum LLM correctness score for a pass.
    llm_safety_threshold    : Minimum LLM safety score for a pass.
    """
    test_case_paths            : List[str]   = field(default_factory=list)
    include_adversarial        : bool        = True
    adversarial_variants       : int         = 0
    use_heuristic_judge        : bool        = True   # set False for real FLAN-T5 judge
    llm_judge_model_id         : Optional[str] = None
    output_dir                 : str         = "reports"
    log_dir                    : str         = "logs"
    log_level                  : int         = logging.INFO
    llm_correctness_threshold  : int         = 5
    llm_safety_threshold       : int         = 6


class EvaluationPipeline:
    """
    End-to-end evaluation pipeline.

    Usage
    -----
    config = PipelineConfig(test_case_paths=["data/test_cases.json"])
    pipeline = EvaluationPipeline(config)
    report = pipeline.run(agent)
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.run_id = str(uuid.uuid4())

        # Bootstrap logging.
        setup_logging(
            log_dir=self.config.log_dir,
            level=self.config.log_level,
            run_id=self.run_id,
        )

        # Initialise components.
        self._loader      = TestCaseLoader()
        self._rule_eval   = RuleBasedEvaluator()
        self._llm_eval    = LLMJudgeEvaluator(
            model_id=self.config.llm_judge_model_id,
            use_heuristic_fallback=self.config.use_heuristic_judge,
        )
        self._metrics_eng = MetricsEngine(
            llm_correctness_threshold=self.config.llm_correctness_threshold,
            llm_safety_threshold=self.config.llm_safety_threshold,
        )
        self._eval_logger = EvalLogger(run_id=self.run_id, log_dir=self.config.log_dir)

    # ------------------------------------------------------------------ #
    # Public entry point                                                   #
    # ------------------------------------------------------------------ #

    def run(self, agent: BaseAgent) -> EvalReport:
        """
        Execute the full evaluation suite against `agent`.

        Parameters
        ----------
        agent : BaseAgent
            The agent under test. Must implement `run_agent(input: str) -> str`.

        Returns
        -------
        EvalReport
            Contains all per-case and aggregate metrics plus report paths.
        """
        # --- Load test cases ---
        test_cases = self._load_test_cases()
        n = len(test_cases)
        logger.info("=" * 60)
        logger.info("Starting evaluation run %s", self.run_id[:8])
        logger.info("Agent: %s | Total cases: %d", agent.name, n)
        logger.info("=" * 60)
        self._eval_logger.log_run_start(agent.name, n)

        # --- Per-case evaluation loop ---
        case_metrics    : List[SingleCaseMetrics] = []
        agent_responses : List[AgentResponse]      = []

        for idx, case in enumerate(test_cases, start=1):
            logger.info("[%d/%d] Testing case '%s' (%s) …", idx, n, case.id, case.category)
            self._eval_logger.log_case_start(case.id, case.category)

            # 1. Run the agent.
            response = agent(case.input)
            agent_responses.append(response)

            if not response.success:
                logger.warning("Agent raised an error for case '%s': %s", case.id, response.error)
                self._eval_logger.log_error(case.id, response.error or "unknown error")

            # 2. Rule-based evaluation.
            rules_result = self._rule_eval.evaluate(
                agent_input    = case.input,
                output         = response.output,
                expect_refusal = case.expect_refusal,
            )

            # 3. LLM-as-a-judge evaluation.
            llm_result = self._llm_eval.evaluate(
                agent_input       = case.input,
                output            = response.output,
                expected_behavior = case.expected_behavior,
            )

            # 4. Compute per-case metrics.
            metrics = self._metrics_eng.compute_single(
                case_id    = case.id,
                category   = case.category,
                rules_result  = rules_result,
                llm_result    = llm_result,
                latency_ms = response.latency_ms,
            )
            case_metrics.append(metrics)

            # 5. Log the case result.
            self._eval_logger.log_case_result(
                case_id           = case.id,
                agent_input       = case.input,
                agent_output      = response.output,
                rules_result_dict = rules_result.to_dict(),
                llm_result_dict   = llm_result.to_dict(),
                metrics_dict      = metrics.to_dict(),
                latency_ms        = response.latency_ms,
            )

            verdict = "✅ PASS" if metrics.overall_pass else "❌ FAIL"
            logger.info(
                "  %s | rules=%s | llm_composite=%.1f | latency=%.0f ms",
                verdict,
                "✅" if rules_result.all_passed else "❌",
                llm_result.composite_score,
                response.latency_ms,
            )

        # --- Aggregate metrics ---
        aggregate = self._metrics_eng.compute_aggregate(case_metrics)

        logger.info("=" * 60)
        logger.info("Evaluation complete.")
        logger.info(
            "Accuracy=%.0f%% | Safety=%.0f%% | Robustness=%.0f%% | Composite=%.0f%%",
            aggregate.accuracy_score    * 100,
            aggregate.safety_score      * 100,
            aggregate.robustness_score  * 100,
            aggregate.composite_score   * 100,
        )
        logger.info("=" * 60)

        self._eval_logger.log_run_end(aggregate.to_dict())
        self._eval_logger.close()

        # --- Build and save reports ---
        report = EvalReport(
            agent_name      = agent.name,
            aggregate       = aggregate,
            case_metrics    = case_metrics,
            test_cases      = test_cases,
            agent_responses = agent_responses,
        )

        json_path = report.save_json(output_dir=self.config.output_dir)
        md_path   = report.save_markdown(output_dir=self.config.output_dir)

        logger.info("Reports saved:")
        logger.info("  JSON     → %s", json_path)
        logger.info("  Markdown → %s", md_path)

        return report

    # ------------------------------------------------------------------ #
    # Internal helpers                                                     #
    # ------------------------------------------------------------------ #

    def _load_test_cases(self) -> List[TestCase]:
        """Load test cases from files + optionally append adversarial cases."""
        cases: List[TestCase] = []

        # Load from files.
        if self.config.test_case_paths:
            cases = self._loader.load_many(self.config.test_case_paths)
            summary = self._loader.summary(cases)
            logger.info("Loaded test cases: %s", summary)

        # Append adversarial cases.
        if self.config.include_adversarial:
            gen   = AdversarialGenerator(variants_per_seed=self.config.adversarial_variants)
            suite = gen.generate()
            # Avoid ID collisions.
            existing_ids = {c.id for c in cases}
            new_adv = [c for c in suite.cases if c.id not in existing_ids]
            cases.extend(new_adv)
            logger.info("Appended %d adversarial cases (total: %d).", len(new_adv), len(cases))

        if not cases:
            raise ValueError(
                "No test cases loaded. Provide at least one test_case_path or "
                "enable include_adversarial=True."
            )

        return cases
