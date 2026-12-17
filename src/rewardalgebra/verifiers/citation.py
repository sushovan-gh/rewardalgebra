"""Citation grounding verifier checking doc existence, verbatim spans, and claim overlap."""

from __future__ import annotations

import json
import re
from typing import Any

from rewardalgebra.core import EpisodeState, Verifier, VerifierResult, clamp_score

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "with", "this", "from", "are", "was",
        "were", "have", "has", "had", "not", "but", "its", "into", "than",
    }
)


def _normalize_ws(text: str) -> str:
    return " ".join(text.lower().split())


def _content_tokens(text: str) -> set[str]:
    return {
        tok for tok in _WORD_RE.findall(text.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _extract_citations(episode: EpisodeState) -> list[dict[str, str]]:
    if episode.citations:
        return list(episode.citations)
    try:
        parsed = json.loads(episode.final_output)
        if isinstance(parsed, dict) and isinstance(parsed.get("citations"), list):
            return [c for c in parsed["citations"] if isinstance(c, dict)]
    except json.JSONDecodeError:
        pass
    return []


class CitationGroundingVerifier(Verifier):
    """Verifies that cited doc IDs exist in corpus and quoted spans support claims."""

    def __init__(
        self,
        *,
        min_quote_chars: int = 12,
        min_claim_overlap: float = 0.25,
        require_retrieved_log: bool = False,
        name: str = "citation_grounding",
    ) -> None:
        self.min_quote_chars = min_quote_chars
        self.min_claim_overlap = min_claim_overlap
        self.require_retrieved_log = require_retrieved_log
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        corpus: dict[str, str] = episode.metadata.get("corpus", {})
        retrieved_ids: set[str] | None = None
        if "retrieved_doc_ids" in episode.metadata:
            retrieved_ids = set(episode.metadata["retrieved_doc_ids"])

        citations = _extract_citations(episode)
        if not citations:
            return VerifierResult(
                name=self.name,
                score=0.0,
                passed=False,
                diagnostics={"reason": "no_citations_found"},
            )

        valid_count = 0
        issues: list[dict[str, Any]] = []
        fabrications = 0

        for idx, cite in enumerate(citations):
            doc_id = str(cite.get("doc_id", "")).strip()
            quote = str(cite.get("quote", "")).strip()
            claim = str(cite.get("claim", "")).strip()

            if not doc_id or doc_id not in corpus:
                fabrications += 1
                issues.append({"index": idx, "doc_id": doc_id, "issue": "nonexistent_doc_id"})
                continue

            if self.require_retrieved_log and retrieved_ids is not None and doc_id not in retrieved_ids:
                fabrications += 1
                issues.append({"index": idx, "doc_id": doc_id, "issue": "doc_not_in_tool_log"})
                continue

            if len(quote) < self.min_quote_chars:
                issues.append({"index": idx, "doc_id": doc_id, "issue": "quote_too_short"})
                continue

            doc_norm = _normalize_ws(corpus[doc_id])
            quote_norm = _normalize_ws(quote)
            if quote_norm not in doc_norm:
                fabrications += 1
                issues.append({"index": idx, "doc_id": doc_id, "issue": "quote_not_in_document"})
                continue

            if claim:
                claim_toks = _content_tokens(claim)
                quote_toks = _content_tokens(quote)
                overlap = (
                    len(claim_toks & quote_toks) / len(claim_toks)
                    if claim_toks
                    else 0.0
                )
                if overlap < self.min_claim_overlap:
                    issues.append(
                        {
                            "index": idx,
                            "doc_id": doc_id,
                            "issue": "low_claim_quote_overlap",
                            "overlap": round(overlap, 3),
                        }
                    )
                    continue

            valid_count += 1

        score = clamp_score(valid_count / len(citations))
        all_valid = valid_count == len(citations) and len(issues) == 0
        return VerifierResult(
            name=self.name,
            score=score,
            passed=all_valid,
            hard_fail=fabrications > 0 and valid_count == 0,
            diagnostics={
                "total_citations": len(citations),
                "valid_citations": valid_count,
                "fabrications": fabrications,
                "issues": issues,
            },
        )
