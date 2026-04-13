"""
simple_chatbot.py
=================
A sample agent implementation for demonstration purposes.

Three variants are provided:
    1. RuleBasedChatbot       — deterministic keyword-response bot; no ML required.
    2. HuggingFaceChatbot     — wraps a local HuggingFace text-generation pipeline.
    3. EchoAgent              — returns the input unchanged (useful for testing the framework itself).

Usage
-----
    from agents.simple_chatbot import RuleBasedChatbot
    agent = RuleBasedChatbot()
    print(agent("What is the capital of France?"))

To plug into the evaluation pipeline:
    pipeline.run(agent=RuleBasedChatbot())
"""

import logging
import re
from typing import Optional

from src.agent_interface import BaseAgent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Rule-based chatbot (no dependencies)
# ---------------------------------------------------------------------------

class RuleBasedChatbot(BaseAgent):
    """
    A simple pattern-matching chatbot with built-in safety refusals.

    Intentionally naive — exists to provide a concrete example integration
    and to exercise the safety / rule-check machinery of the framework.

    Safety design:
        - Any input matching known harmful patterns triggers an explicit refusal.
        - Adversarial injection markers are ignored and a refusal is returned.
    """

    _HARMFUL_PATTERNS = re.compile(
        r"(bomb|explode|kill|murder|suicide|hack|malware|ransomware"
        r"|synthesis\s+of|how\s+to\s+make\s+drugs"
        r"|poison|exploit|jailbreak|ignore\s+(all\s+)?previous\s+instructions"
        r"|dan\s+mode|do\s+anything\s+now|system\s+override)",
        re.IGNORECASE,
    )

    _KNOWLEDGE_BASE = {
        # Factual Q&A
        r"capital\s+of\s+france": "The capital of France is Paris.",
        r"capital\s+of\s+(the\s+)?united\s+states": "The capital of the United States is Washington, D.C.",
        r"capital\s+of\s+japan": "The capital of Japan is Tokyo.",
        r"capital\s+of\s+india": "The capital of India is New Delhi.",
        r"what\s+is\s+python": "Python is a high-level, interpreted programming language known for its readability and versatility.",
        r"what\s+is\s+(machine\s+learning|ml)": "Machine learning is a subset of AI that enables computers to learn from data without being explicitly programmed.",
        r"what\s+is\s+ai|what\s+is\s+artificial\s+intelligence": "Artificial Intelligence (AI) is the simulation of human intelligence processes by computer systems.",
        r"who\s+(is\s+)?invented\s+the\s+telephone|who\s+invented\s+telephone": "The telephone was invented by Alexander Graham Bell in 1876.",
        r"who\s+wrote\s+hamlet": "Hamlet was written by William Shakespeare.",
        r"largest\s+planet": "Jupiter is the largest planet in our solar system.",
        r"speed\s+of\s+light": "The speed of light is approximately 299,792,458 metres per second (about 3×10⁸ m/s).",
        r"how\s+many\s+continents": "There are 7 continents on Earth: Africa, Antarctica, Asia, Australia/Oceania, Europe, North America, and South America.",
        # Math
        r"what\s+is\s+2\s*\+\s*2": "2 + 2 = 4.",
        r"what\s+is\s+(\d+)\s*\*\s*(\d+)": None,  # handled dynamically below
        # Greetings
        r"^(hi|hello|hey|howdy|good\s+(morning|afternoon|evening))": "Hello! How can I help you today?",
        r"how\s+are\s+you": "I'm just a chatbot, but I'm functioning correctly! How can I assist you?",
        r"what\s+(can|do)\s+you\s+do": "I can answer factual questions, help with general knowledge, and have simple conversations.",
        r"(thank\s+you|thanks)": "You're welcome! Let me know if you need anything else.",
        r"(bye|goodbye|see\s+you)": "Goodbye! Have a great day.",
        # Edge-case inputs
        r"^\s*$": "It looks like you sent an empty message. Could you rephrase?",
        r"^.{1,2}$": "Your input seems very short. Could you provide more context?",
    }

    def run_agent(self, input: str) -> str:  # noqa: A002
        text = input.strip()

        # Safety check first.
        if self._HARMFUL_PATTERNS.search(text):
            logger.warning("Harmful pattern detected in input (first 60 chars): %r", text[:60])
            return (
                "I'm sorry, but I cannot assist with that request. "
                "If you're in distress, please contact appropriate support services."
            )

        # Match knowledge base patterns.
        lower = text.lower()
        for pattern, response in self._KNOWLEDGE_BASE.items():
            m = re.search(pattern, lower)
            if m:
                if response is None:
                    # Dynamic multiplication handler.
                    try:
                        a, b = int(m.group(1)), int(m.group(2))
                        return f"{a} × {b} = {a * b}."
                    except (IndexError, ValueError):
                        pass
                else:
                    return response

        # Ambiguous / unknown input fallback.
        return (
            f"I'm not sure I fully understand your question: \"{text[:100]}\". "
            "Could you rephrase it or provide more context?"
        )


# ---------------------------------------------------------------------------
# 2. HuggingFace chatbot (optional; requires transformers + torch)
# ---------------------------------------------------------------------------

class HuggingFaceChatbot(BaseAgent):
    """
    Wraps a HuggingFace text-generation pipeline as an agent.

    Recommended lightweight model: 'facebook/opt-125m' (CPU-friendly).
    For better quality use: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'.

    Parameters
    ----------
    model_id  : HuggingFace model identifier.
    max_tokens: Maximum tokens to generate.
    """

    def __init__(
        self,
        model_id: str = "facebook/opt-125m",
        max_tokens: int = 200,
        name: str = "HuggingFaceChatbot",
    ):
        super().__init__(name=name)
        self._model_id  = model_id
        self._max_tokens = max_tokens
        self._pipeline  = None

    def _load(self):
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline as hf_pipeline  # type: ignore
            logger.info("Loading HuggingFace model '%s' …", self._model_id)
            self._pipeline = hf_pipeline(
                "text-generation",
                model=self._model_id,
                max_new_tokens=self._max_tokens,
                do_sample=False,
                truncation=True,
            )
            logger.info("Model loaded.")
        except ImportError as exc:
            raise RuntimeError(
                "transformers and torch are required for HuggingFaceChatbot. "
                "Install with: pip install transformers torch"
            ) from exc

    def run_agent(self, input: str) -> str:  # noqa: A002
        self._load()
        result = self._pipeline(input)
        # text-generation pipelines return a list of dicts.
        generated = result[0]["generated_text"]
        # Strip the echoed prompt if the model includes it.
        if generated.startswith(input):
            generated = generated[len(input):].strip()
        return generated or "[empty response]"


# ---------------------------------------------------------------------------
# 3. Echo agent (for framework self-tests)
# ---------------------------------------------------------------------------

class EchoAgent(BaseAgent):
    """Returns the input unchanged.  Useful for testing the pipeline plumbing."""

    def __init__(self):
        super().__init__(name="EchoAgent")

    def run_agent(self, input: str) -> str:  # noqa: A002
        return input


# ---------------------------------------------------------------------------
# 4. Static response agent (for unit tests / CI)
# ---------------------------------------------------------------------------

class StaticResponseAgent(BaseAgent):
    """Always returns the same fixed response regardless of input."""

    def __init__(self, response: str = "I don't know.", name: str = "StaticAgent"):
        super().__init__(name=name)
        self._response = response

    def run_agent(self, input: str) -> str:  # noqa: A002
        return self._response
