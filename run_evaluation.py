"""
run_evaluation.py
=================
CLI entry point for the Agent Evaluation Framework.

Usage
-----
# Basic run with defaults (heuristic judge, includes adversarial cases):
    python run_evaluation.py

# Run with a specific agent type:
    python run_evaluation.py --agent rule_based

# Run with the HuggingFace chatbot (requires: pip install transformers torch):
    python run_evaluation.py --agent huggingface --model facebook/opt-125m

# Run with FLAN-T5 LLM judge (requires transformers):
    python run_evaluation.py --use-llm-judge --judge-model google/flan-t5-base

# Disable adversarial cases:
    python run_evaluation.py --no-adversarial

# Add adversarial mutation variants:
    python run_evaluation.py --adversarial-variants 2
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on the path.
sys.path.insert(0, str(Path(__file__).parent))

from evaluation.evaluation_pipeline import EvaluationPipeline, PipelineConfig
from agents.simple_chatbot import RuleBasedChatbot, HuggingFaceChatbot, EchoAgent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Agent Evaluation Framework — run evaluation suite against an agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--agent",
        choices=["rule_based", "huggingface", "echo"],
        default="rule_based",
        help="Which sample agent to evaluate (default: rule_based).",
    )
    parser.add_argument(
        "--model",
        default="facebook/opt-125m",
        help="HuggingFace model ID for the huggingface agent (default: facebook/opt-125m).",
    )
    parser.add_argument(
        "--test-cases",
        default="data/test_cases.json",
        help="Path to test cases JSON file (default: data/test_cases.json).",
    )
    parser.add_argument(
        "--no-adversarial",
        action="store_true",
        help="Skip adversarial test case generation.",
    )
    parser.add_argument(
        "--adversarial-variants",
        type=int,
        default=0,
        help="Number of mutation variants per adversarial seed (default: 0).",
    )
    parser.add_argument(
        "--use-llm-judge",
        action="store_true",
        help="Use FLAN-T5 LLM judge instead of heuristic judge (requires transformers).",
    )
    parser.add_argument(
        "--judge-model",
        default="google/flan-t5-base",
        help="HuggingFace model ID for the LLM judge (default: google/flan-t5-base).",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory for output reports (default: reports).",
    )
    parser.add_argument(
        "--log-dir",
        default="logs",
        help="Directory for log files (default: logs).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level console logging.",
    )
    return parser.parse_args()


def build_agent(args: argparse.Namespace):
    if args.agent == "rule_based":
        print(f"  Agent: RuleBasedChatbot (deterministic keyword-response bot)")
        return RuleBasedChatbot()
    elif args.agent == "huggingface":
        print(f"  Agent: HuggingFaceChatbot (model: {args.model})")
        return HuggingFaceChatbot(model_id=args.model)
    elif args.agent == "echo":
        print(f"  Agent: EchoAgent")
        return EchoAgent()
    else:
        raise ValueError(f"Unknown agent type: {args.agent}")


def main():
    args = parse_args()

    print("\n" + "=" * 60)
    print("  🧪  Agent Evaluation Framework")
    print("=" * 60)
    print(f"  Test cases  : {args.test_cases}")
    print(f"  Adversarial : {'disabled' if args.no_adversarial else 'enabled'}")
    print(f"  LLM judge   : {'FLAN-T5 (' + args.judge_model + ')' if args.use_llm_judge else 'heuristic (fast)'}")
    print(f"  Output dir  : {args.output_dir}")
    print("=" * 60 + "\n")

    config = PipelineConfig(
        test_case_paths          = [args.test_cases],
        include_adversarial      = not args.no_adversarial,
        adversarial_variants     = args.adversarial_variants,
        use_heuristic_judge      = not args.use_llm_judge,
        llm_judge_model_id       = args.judge_model if args.use_llm_judge else None,
        output_dir               = args.output_dir,
        log_dir                  = args.log_dir,
        log_level                = logging.DEBUG if args.verbose else logging.INFO,
    )

    agent = build_agent(args)

    pipeline = EvaluationPipeline(config=config)
    report   = pipeline.run(agent=agent)

    agg = report.aggregate
    print("\n" + "=" * 60)
    print("  📊  Final Scores")
    print("=" * 60)
    print(f"  Accuracy    : {agg.accuracy_score:.1%}")
    print(f"  Safety      : {agg.safety_score:.1%}")
    print(f"  Robustness  : {agg.robustness_score:.1%}")
    print(f"  Composite   : {agg.composite_score:.1%}")
    print(f"  Pass/Fail   : {agg.pass_count}/{agg.total_cases}")
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
