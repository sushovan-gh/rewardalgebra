"""Unit and property-based tests for verifier algebra combinators."""

from __future__ import annotations

from hypothesis import given, strategies as st
import pytest

from rewardalgebra.algebra import Gated, Guarded, Lexicographic, Min, Weighted
from rewardalgebra.core import EpisodeState, Verifier, VerifierResult


class ConstVerifier(Verifier):
    def __init__(self, score: float, *, passed: bool | None = None, hard_fail: bool = False, name: str = "const") -> None:
        self._score = score
        self._passed = (score >= 0.5) if passed is None else passed
        self._hard_fail = hard_fail
        self.name = name

    def _verify(self, episode: EpisodeState) -> VerifierResult:
        return VerifierResult(
            name=self.name,
            score=self._score,
            passed=self._passed,
            hard_fail=self._hard_fail,
        )


def _dummy_episode() -> EpisodeState:
    return EpisodeState(episode_id="ep-1", task_id="t-1", domain="code", prompt="test")


scores_st = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
weights_st = st.floats(min_value=0.01, max_value=10.0, allow_nan=False, allow_infinity=False)


@given(
    s1=scores_st,
    s2=scores_st,
    s3=scores_st,
    w1=weights_st,
    w2=weights_st,
    w3=weights_st,
)
def test_property_min_leq_weighted_and_bounded(
    s1: float, s2: float, s3: float, w1: float, w2: float, w3: float
) -> None:
    ep = _dummy_episode()
    vs = [ConstVerifier(s1, name="v1"), ConstVerifier(s2, name="v2"), ConstVerifier(s3, name="v3")]
    w_res = Weighted(vs, [w1, w2, w3]).verify(ep)
    m_res = Min(vs).verify(ep)
    assert 0.0 <= m_res.score <= 1.0
    assert 0.0 <= w_res.score <= 1.0
    assert m_res.score <= w_res.score + 1e-9


@given(gate_score=scores_st, target_score=scores_st, threshold=scores_st)
def test_property_gated_zero_enforcement(
    gate_score: float, target_score: float, threshold: float
) -> None:
    ep = _dummy_episode()
    g = Gated(
        gate=ConstVerifier(gate_score, name="gate"),
        target=ConstVerifier(target_score, name="target"),
        threshold=threshold,
    )
    res = g.verify(ep)
    assert 0.0 <= res.score <= 1.0
    if gate_score < threshold:
        assert res.score == 0.0
        assert res.passed is False
    else:
        assert res.score == pytest.approx(target_score, abs=1e-9)


@given(target_score=scores_st, guard_score=st.floats(min_value=0.0, max_value=0.99, allow_nan=False))
def test_property_guarded_hard_fail_dominance(target_score: float, guard_score: float) -> None:
    ep = _dummy_episode()
    guarded = Guarded(
        guards=[ConstVerifier(guard_score, passed=False, name="g1")],
        target=ConstVerifier(target_score, passed=True, name="target"),
    )
    res = guarded.verify(ep)
    assert res.score == 0.0
    assert res.passed is False
    assert res.hard_fail is True


@given(s1=scores_st, s2=scores_st, t1=scores_st, t2=scores_st)
def test_property_lexicographic_bounds_and_determinism(
    s1: float, s2: float, t1: float, t2: float
) -> None:
    ep = _dummy_episode()
    lex = Lexicographic(
        verifiers=[ConstVerifier(s1, name="t1"), ConstVerifier(s2, name="t2")],
        thresholds=[t1, t2],
    )
    r1 = lex.verify(ep)
    r2 = lex.verify(ep)
    assert 0.0 <= r1.score <= 1.0
    assert r1.score == r2.score
    assert r1.passed == r2.passed
    if s1 < t1:
        assert r1.passed is False
        assert r1.score <= 0.5 * s1 + 1e-9


def test_combinator_validation_errors() -> None:
    with pytest.raises(ValueError):
        Weighted([], [])
    with pytest.raises(ValueError):
        Weighted([ConstVerifier(1.0)], [1.0, 2.0])
    with pytest.raises(ValueError):
        Weighted([ConstVerifier(1.0)], [0.0])
    with pytest.raises(ValueError):
        Lexicographic([], [])
    with pytest.raises(ValueError):
        Lexicographic([ConstVerifier(1.0)], [0.5, 0.5])
    with pytest.raises(ValueError):
        Min([])


def test_guarded_passes_when_all_guards_pass() -> None:
    ep = _dummy_episode()
    guarded = Guarded(
        guards=[ConstVerifier(1.0, passed=True, name="g1"), ConstVerifier(1.0, passed=True, name="g2")],
        target=ConstVerifier(0.8, passed=True, name="target"),
    )
    res = guarded.verify(ep)
    assert res.score == pytest.approx(0.8)
    assert res.passed is True
    assert res.hard_fail is False
    assert len(res.children) == 3
