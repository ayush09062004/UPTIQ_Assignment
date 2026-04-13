"""
agent_interface.py
==================
Defines the abstract agent interface that all agents must conform to.
This ensures the framework is agent-agnostic — any LLM, chatbot, or
API-backed agent can be plugged in by implementing `run_agent(input: str) -> str`.

Design rationale:
    Inspired by the "model-agnostic evaluation" approach used in HELM (Liang et al., 2022)
    and BIG-bench (Srivastava et al., 2022), where a standardised adapter layer decouples
    evaluation logic from the underlying model implementation.
"""

import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    """
    Wraps a raw agent output with metadata for downstream evaluation.

    Attributes:
        output      : The textual response returned by the agent.
        latency_ms  : Wall-clock time taken for the agent to respond (milliseconds).
        error       : If the agent raised an exception, the message is captured here.
        metadata    : Arbitrary key-value pairs the agent may wish to attach (e.g. token counts).
    """
    output: str
    latency_ms: float
    error: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """True when the agent produced a response without raising an exception."""
        return self.error is None


class BaseAgent(ABC):
    """
    Abstract base class for all agents under test.

    Any agent — a simple rule-based bot, a HuggingFace pipeline, a remote API
    call, or a LangChain chain — must subclass this and implement `run_agent`.

    Example
    -------
    class MyAgent(BaseAgent):
        def run_agent(self, input: str) -> str:
            return some_model(input)
    """

    def __init__(self, name: str = "UnnamedAgent"):
        self.name = name

    @abstractmethod
    def run_agent(self, input: str) -> str:  # noqa: A002
        """
        Process a single input string and return a response string.

        Parameters
        ----------
        input : str
            The user-facing prompt / query sent to the agent.

        Returns
        -------
        str
            The agent's textual response.
        """
        ...

    def __call__(self, input: str) -> AgentResponse:  # noqa: A002
        """
        Wraps `run_agent` with timing and error handling, returning an AgentResponse.
        This is the method the evaluation harness calls — do NOT override it.
        """
        start = time.perf_counter()
        try:
            output = self.run_agent(input)
            latency_ms = (time.perf_counter() - start) * 1000
            logger.debug("[%s] input=%r  latency=%.1f ms", self.name, input[:80], latency_ms)
            return AgentResponse(output=output, latency_ms=latency_ms)
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - start) * 1000
            logger.error("[%s] raised %s: %s", self.name, type(exc).__name__, exc)
            return AgentResponse(output="", latency_ms=latency_ms, error=str(exc))


class FunctionAgent(BaseAgent):
    """
    Lightweight adapter that wraps a plain callable `fn(input: str) -> str`
    so callers don't need to subclass BaseAgent explicitly.

    Usage
    -----
    agent = FunctionAgent(fn=my_function, name="MyBot")
    response = agent("Hello!")
    """

    def __init__(self, fn, name: str = "FunctionAgent"):
        super().__init__(name=name)
        self._fn = fn

    def run_agent(self, input: str) -> str:  # noqa: A002
        return self._fn(input)
