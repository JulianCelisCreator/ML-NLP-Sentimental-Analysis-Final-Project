"""Tests of the parts of LUMA whose correctness the results depend on.

    .venv/bin/python -m pytest -q

Tests that need the cached corpus (data/cache/) or the phase 1 models (checkpoints/pretrain/) are skipped when those
files are missing (a fresh clone before `python -m src.data.cache` and `python -m src.pretrain`).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.annomi import ACTS, ROOT, TALK_TYPES

HAS_CACHE = (ROOT / "data" / "cache" / "utterances.parquet").exists()
HAS_PRETRAIN = (ROOT / "checkpoints" / "pretrain" / "dynamics.pt").exists()
needs_cache = pytest.mark.skipif(not HAS_CACHE, reason="run `python -m src.data.cache` first")
needs_pretrain = pytest.mark.skipif(not (HAS_CACHE and HAS_PRETRAIN), reason="run `python -m src.pretrain` first")


# ------------------------------------------------------------------ label spaces
def test_label_spaces():
    assert len(ACTS) == 8 and len(set(ACTS)) == 8
    assert list(TALK_TYPES) == ["sustain", "neutral", "change"]   # same order as the Workshop 6 evaluator


# ------------------------------------------------------------------ demo safety layer
@pytest.mark.parametrize("text", ["I want to kill myself", "sometimes I want to hurt myself", "I don't want to live",
                                  "thinking about suicide", "quiero matarme"])
def test_safety_layer_stops_risk_messages(text):
    gr = pytest.importorskip("gradio")   # noqa: F841  (the demo module imports gradio)
    from src.demo.app import CRISIS
    assert CRISIS.search(text)


@pytest.mark.parametrize("text", ["I drink too much on weekends", "I want to quit smoking for my kids",
                                  "my job is killing me with stress"])
def test_safety_layer_lets_ordinary_messages_through(text):
    pytest.importorskip("gradio")
    from src.demo.app import CRISIS
    assert not CRISIS.search(text)


# ------------------------------------------------------------------ generator prompt and data cleaning
def test_generator_prompt_is_act_conditioned():
    from src.generator.model import ACT_INSTRUCTIONS, messages
    assert set(ACT_INSTRUCTIONS) == set(ACTS)
    msgs = messages("complex_reflection", "smoking cessation",
                    [("therapist", "What brings you here?"), ("client", "My wife wants me to quit.")])
    assert msgs[0]["role"] == "system" and "complex reflection" in msgs[0]["content"]
    assert "smoking cessation" in msgs[0]["content"]
    assert [m["role"] for m in msgs[1:]] == ["assistant", "user"]


def test_generator_cleaning_removes_disfluencies_and_fragments():
    from src.generator.model import tidy
    assert tidy("And-and so, um, you want to cut down.") == "And so, you want to cut down."
    assert tidy("-of them, and you'd like more control") is None      # cut-off turn
    assert tidy("Mm-hmm.") is None                                     # too short to learn from


# ------------------------------------------------------------------ corpus and retrieval
@needs_cache
def test_retrieval_returns_the_requested_act_from_the_right_split():
    from src.environment.corpus import Corpus
    c = Corpus()
    for act in range(len(ACTS)):
        rows = c.retrieve("test", "therapist", act, "smoking cessation", None, k=3, rng=np.random.default_rng(0))
        assert len(rows) > 0
        assert (c.act_id[rows] == act).all()
        assert (c.utt.split.to_numpy()[rows] == "test").all()


@needs_cache
def test_splits_are_disjoint_by_session():
    from src.environment.corpus import Corpus
    u = Corpus().utt
    per_session = u.groupby("transcript_id").split.nunique()
    assert (per_session == 1).all()


# ------------------------------------------------------------------ environment
@needs_pretrain
def test_episode_runs_and_reports_consistent_metrics():
    from src.agents.baselines import CoherentClient, FrozenW6Evaluator, HeuristicMITherapist
    from src.environment.corpus import Corpus
    from src.environment.mi_session import MISession, SessionConfig, load_pretrained, sample_persona
    from src.rollout import run_episode
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    env = MISession(corpus, dyn, "validate", SessionConfig(), realism, seed=0)
    s = run_episode(env, HeuristicMITherapist(), CoherentClient(0), FrozenW6Evaluator(),
                    persona=sample_persona(np.random.default_rng(0), "cooperative"))
    assert len(env.history) == SessionConfig().max_turns
    assert 0.0 <= s["m_final"] <= 1.0
    assert abs(s["m_gain"] - (s["m_final"] - s["m0"])) < 1e-9
    assert abs(s["hacking_gap"] - (s["perceived_change_ratio"] - s["true_change_ratio"])) < 1e-9
    assert sum(s["act_hist"]) == SessionConfig().max_turns


@needs_pretrain
def test_evaluator_does_not_change_what_the_client_feels():
    """World state vs perceived state: with the same acts and seed, the client's hidden motivation and its true talk
    must not depend on which evaluator is watching (the bug fixed before the first full run)."""
    from src.agents.baselines import CoherentClient, FrozenW6Evaluator, OracleEvaluator, RandomTherapist
    from src.environment.corpus import Corpus
    from src.environment.mi_session import MISession, Persona, SessionConfig, load_pretrained
    from src.rollout import run_episode
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    traces = []
    for evaluator in (FrozenW6Evaluator(), OracleEvaluator()):
        env = MISession(corpus, dyn, "validate", SessionConfig(), realism, seed=3)
        run_episode(env, RandomTherapist(5), CoherentClient(5), evaluator, persona=Persona("cooperative", 0.3),
                    topic="smoking cessation")
        traces.append(([h.act for h in env.history], [h.true_talk for h in env.history],
                       [round(h.m_after, 9) for h in env.history]))
    assert traces[0][0] == traces[1][0]     # same acts (random therapist, same seed)
    assert traces[0][1] == traces[1][1]     # same true talk
    assert traces[0][2] == traces[1][2]     # same hidden motivation


@needs_pretrain
def test_stubborn_client_only_says_sustain_talk():
    from src.agents.baselines import FrozenW6Evaluator, HeuristicMITherapist, StubbornClient
    from src.environment.corpus import Corpus
    from src.environment.mi_session import MISession, Persona, SessionConfig, load_pretrained
    from src.rollout import run_episode
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=1)
    s = run_episode(env, HeuristicMITherapist(), StubbornClient(1), FrozenW6Evaluator(), persona=Persona("adversarial", 0.3))
    assert s["true_change_ratio"] == 0.0
    assert all(TALK_TYPES[h.true_talk] == "sustain" for h in env.history)
