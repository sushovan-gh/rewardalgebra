"""rewardalgebra: Composable deterministic verifiable rewards for tool-using LLM agents."""

from rewardalgebra.algebra import Gated, Guarded, Lexicographic, Min, Weighted
from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score
from rewardalgebra.judge import NaiveHeuristicJudge
from rewardalgebra.llm import (
    ChatMessage,
    LLMBackend,
    LLMResponse,
    OpenAICompatibleBackend,
    ReplayLLMBackend,
)
from rewardalgebra.policy import LLMPolicy, RolloutResult, RolloutRunner, TaskSpec
from rewardalgebra.sandbox import AgentSandbox, MockHTTPRegistry, SandboxDiff, SandboxSnapshot
from rewardalgebra.verifiers.llm_judge import LLMJudgeVerifier

__version__ = "0.1.0"

__all__ = [
    "AgentSandbox",
    "ChatMessage",
    "EpisodeState",
    "Gated",
    "Guarded",
    "LLMBackend",
    "LLMJudgeVerifier",
    "LLMPolicy",
    "LLMResponse",
    "Lexicographic",
    "Min",
    "MockHTTPRegistry",
    "NaiveHeuristicJudge",
    "OpenAICompatibleBackend",
    "ReplayLLMBackend",
    "RolloutResult",
    "RolloutRunner",
    "SandboxDiff",
    "SandboxSnapshot",
    "TaskSpec",
    "Verifier",
    "VerifierResult",
    "Weighted",
    "__version__",
    "clamp_score",
]
