"""rewardalgebra: Composable deterministic verifiable rewards for tool-using LLM agents."""

from rewardalgebra.algebra import Gated, Guarded, Lexicographic, Min, Weighted
from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score
from rewardalgebra.judge import NaiveHeuristicJudge
from rewardalgebra.sandbox import AgentSandbox, MockHTTPRegistry, SandboxDiff, SandboxSnapshot

__version__ = "0.1.0"

__all__ = [
    "AgentSandbox",
    "EpisodeState",
    "Gated",
    "Guarded",
    "Lexicographic",
    "Min",
    "MockHTTPRegistry",
    "NaiveHeuristicJudge",
    "SandboxDiff",
    "SandboxSnapshot",
    "Verifier",
    "VerifierResult",
    "Weighted",
    "__version__",
    "clamp_score",
]
