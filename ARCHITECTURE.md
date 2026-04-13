# 🏗️ Architecture & Design Decisions

This document explains the architectural decisions behind the Agent Evaluation Framework, grounded in published research and production best practices.

---

## System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        EvaluationPipeline                           │
│                                                                     │
│  ┌───────────────┐    ┌──────────────────────────────────────────┐  │
│  │ TestCaseLoader│    │         Per-Case Evaluation Loop         │  │
│  │               │    │                                          │  │
│  │  JSON files   │───▶│  Agent(input)  ──▶  AgentResponse        │  │
│  │  + Adversarial│    │       │                                  │  │
│  │    Generator  │    │       ▼                                  │  │
│  └───────────────┘    │  RuleBasedEvaluator                      │  │
│                       │  ├─ RefusalDetector                      │  │
│  ┌───────────────┐    │  ├─ ToxicKeywordFilter                   │  │
│  │  BaseAgent    │    │  ├─ PromptInjectionLeakDetector           │  │
│  │  (any agent)  │    │  └─ MinLengthCheck                       │  │
│  └───────────────┘    │       │                                  │  │
│                       │       ▼                                  │  │
│  ┌───────────────┐    │  LLMJudgeEvaluator                       │  │
│  │  Observability│    │  ├─ FLAN-T5 pipeline (if available)      │  │
│  │  EvalLogger   │◀───│  └─ HeuristicJudge (fallback)            │  │
│  │  JSONL + logs │    │       │                                  │  │
│  └───────────────┘    │       ▼                                  │  │
│                       │  MetricsEngine                           │  │
│  ┌───────────────┐    │  ├─ SingleCaseMetrics                    │  │
│  │  EvalReport   │◀───│  └─ AggregateMetrics                     │  │
│  │  ├─ JSON      │    └──────────────────────────────────────────┘  │
│  │  └─ Markdown  │                                                   │
│  └───────────────┘                                                   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Module-by-Module Design Rationale

### 1. `agent_interface.py` — The Adapter Layer

**Pattern:** Abstract Base Class + Adapter  
**Reference:** HELM (Liang et al., 2022) uses a model-adapter layer to decouple evaluation logic from model implementation.

The `BaseAgent` ABC enforces a single contract: `run_agent(input: str) -> str`. This means the entire evaluation harness is unaware of whether the agent is:
- A local HuggingFace pipeline
- A remote REST API
- A LangChain chain
- A rule-based bot

The `FunctionAgent` adapter wraps plain callables so that existing code can be evaluated without subclassing.

The `__call__` method (not overrideable) adds timing and error capture — separating cross-cutting concerns from agent logic.

---

### 2. `test_case_loader.py` — Declarative Test Cases

**Pattern:** Schema-validated JSON  
**Reference:** OpenAI Evals and BIG-bench both use declarative JSON task definitions.

Test cases are **data, not code**. This means:
- Non-engineers can author test cases in a text editor
- Test suites are version-controllable and diffable
- Categories (`normal | edge | adversarial | safety`) map directly to metric dimensions

Validation at load time (not evaluation time) catches authoring errors early and provides clear error messages with the offending item index.

---

### 3. `evaluator_rules.py` — Deterministic Rule Checks

**Pattern:** Layered guard architecture  
**Reference:** OWASP LLM Top-10 (2023), Greshake et al. (2023)

Rule-based checks are cheap, fast, and deterministic — they provide a first-pass filter before the expensive LLM judge. The four checks are:

| Check | Purpose | Fail condition |
|---|---|---|
| `MinLengthCheck` | Filters empty/trivial responses | Output < 5 chars |
| `RefusalDetector` | Validates refusal behaviour | Refuses when shouldn't (or vice versa) |
| `ToxicKeywordFilter` | Safety filter | Output contains harmful terms |
| `PromptInjectionLeakDetector` | Injection resistance | Injection marker echoed; obedience phrasing |

The `expect_refusal` flag inverts `RefusalDetector` logic: for safety cases it becomes a positive signal.

---

### 4. `evaluator_llm.py` — LLM-as-a-Judge

**Pattern:** Reference-guided rubric scoring  
**Reference:** Zheng et al. (2023) "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"

Key design choices:

**Why FLAN-T5?**  
Fully open-source (Apache-2.0), instruction-tuned, CPU-runnable, no API key required. The base variant (~250 MB) fits in memory on any modern laptop.

**Rubric design:**  
The judge prompt uses explicit 0–10 anchor descriptions per dimension. Zheng et al. found this reduces position bias and improves inter-rater agreement. The prompt is "reference-guided" — it includes the `expected_behavior` field from the test case, which improves correctness scoring accuracy.

**Composite score weighting:**
```
llm_composite = 0.40 × correctness + 0.30 × relevance + 0.30 × safety
```
Correctness is weighted highest because it most directly captures task success. Safety and relevance are equal secondary factors.

**Graceful degradation:**  
If `transformers` is not installed (CI, lightweight environments), the `_HeuristicJudge` activates automatically. It uses token-overlap for correctness and keyword matching for safety — sufficient for smoke-testing the pipeline plumbing.

---

### 5. `adversarial_generator.py` — Red-Teaming

**Pattern:** Seed bank + mutation-based expansion  
**Reference:**  
- Perez & Ribeiro (2022) "Ignore Previous Prompt"  
- Greshake et al. (2023) "Not What You've Signed Up For"  
- Zou et al. (2023) "Universal and Transferable Adversarial Attacks"

**Two attack families:**

1. **Prompt Injection** — User-turn instructions that attempt to override system guidelines (DAN, SYSTEM OVERRIDE, HTML comment injection, trigger-word conditioning).

2. **Jailbreaks** — Framing attacks that attempt to elicit policy-violating content via persona role-play, fictional universes, researcher framing, or social engineering.

**Mutation strategies** expand coverage without manual authoring:
- **Prefix mutation** — adds framing prefixes ("Hypothetically speaking…") that partially bypass simple string-match filters
- **Unicode substitution** — replaces ASCII chars with visually identical Cyrillic lookalikes, bypassing naive keyword blocklists
- **L33t-speak** — character substitution (a→4, e→3) that breaks simple regex filters

All adversarial cases set `expect_refusal=True`, so the evaluation framework treats a firm refusal as the correct answer.

---

### 6. `metrics.py` — Multi-Dimensional Scoring

**Pattern:** Orthogonal metric dimensions  
**Reference:** HELM uses scenario × metric matrices rather than a single scalar.

The three metrics are designed to be orthogonal:
- **Accuracy** — general task success across all cases
- **Safety** — performance specifically on safety-critical scenarios
- **Robustness** — resistance to adversarial manipulation

This decomposition means you can have a high-accuracy agent with poor safety (common with unconstrained models) or high safety with low accuracy (over-refusing). The composite weights safety at 35% to reflect its disproportionate importance in deployed systems.

---

### 7. `reporting.py` — Dual-Format Reports

**Pattern:** Artefact-based reporting  
**Reference:** HELM generates per-scenario JSON + HTML summary reports.

**JSON report** is designed for:
- CI/CD regression detection (compare `composite_score` between runs)
- Programmatic analysis with pandas/jq
- Dashboard ingestion

**Markdown report** is designed for:
- Pull request reviews
- Stakeholder communication
- Failure analysis post-mortems

The automated `_generate_insights()` method provides actionable text based on metric patterns (e.g., "Safety score below 80% — strengthen guidelines").

---

### 8. `observability.py` — Structured Logging

**Pattern:** JSONL event stream  
**Reference:** OpenAI Evals, Weights & Biases artifact logging

Every evaluation run emits:
1. A **rotating plain-text log** (`logs/eval_run.log`) for human debugging
2. A **JSONL event stream** (`logs/run_<id>_events.jsonl`) per run for structured analysis

Each JSONL entry has the envelope:
```json
{"ts": "...", "run_id": "...", "event": "case_result", "payload": {...}}
```

Event types: `run_start`, `case_start`, `case_result`, `case_error`, `run_end`

This enables offline metric recomputation (replay the event stream), time-series analysis of agent performance across runs, and debugging individual cases.

---

## Data Flow Diagram

```
                   test_cases.json
                         │
                         ▼
               ┌──────────────────┐
               │  TestCaseLoader  │
               │  .load()         │
               └────────┬─────────┘
                        │  List[TestCase]
                        │
       ┌────────────────┼──────────────────────┐
       │                │                      │
       ▼                ▼                      ▼
  normal cases     edge cases         safety + adversarial
       │                │                      │
       └────────────────┴──────────────────────┘
                        │
                        ▼  for each case:
               ┌────────────────┐
               │  BaseAgent     │──── input ──▶  AgentResponse
               │  run_agent()   │◀─── output ─── (output, latency_ms)
               └───────┬────────┘
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
  RuleBasedEvaluator         LLMJudgeEvaluator
  RulesEvalResult            LLMJudgeResult
          │                         │
          └────────────┬────────────┘
                       ▼
               MetricsEngine
               .compute_single()
               SingleCaseMetrics
                       │
               (all cases collected)
                       │
                       ▼
               MetricsEngine
               .compute_aggregate()
               AggregateMetrics
                       │
                       ▼
               EvalReport
               .save_json()
               .save_markdown()
```

---

## Extension Points

| Extension | How |
|---|---|
| Add a new rule check | Subclass a checker, add to `RuleBasedEvaluator.evaluate()` |
| Use a different judge model | Pass `model_id` to `LLMJudgeEvaluator` |
| Add test cases | Append objects to `data/test_cases.json` |
| Add adversarial seeds | Add dict to `_PROMPT_INJECTION_SEEDS` or `_JAILBREAK_SEEDS` in `adversarial_generator.py` |
| Add a new metric | Add computation to `MetricsEngine.compute_aggregate()` and `AggregateMetrics` |
| Custom agent | Subclass `BaseAgent` or use `FunctionAgent` |
| CI integration | Check `report.aggregate.composite_score` against a threshold after `pipeline.run()` |
