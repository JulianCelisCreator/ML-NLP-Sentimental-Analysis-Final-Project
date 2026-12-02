from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.demo.ui import _analyze_transcript, _parse_transcript, _render_transcript, _save_analysis_review


class FakeEngine:
    def __init__(self):
        self.c = SimpleNamespace(
            utt=pd.DataFrame([
                {"transcript_id": 7, "turn": 0, "interlocutor": "therapist", "topic": "smoking",
                 "split": "test", "text": "What would you like to change?", "talk_type": None, "act": "open_question"},
                {"transcript_id": 7, "turn": 1, "interlocutor": "client", "topic": "smoking",
                 "split": "test", "text": "I want to quit <smoking>.", "talk_type": "change", "act": None},
            ]),
            eval_probs=np.array([[0.1, 0.1, 0.8], [0.1, 0.1, 0.8]], dtype=np.float32),
            talk_id=np.array([-1, 2]),
        )

    @staticmethod
    def perceive(text):
        return np.array([0.1, 0.2, 0.7]), np.zeros(2), np.zeros(2)


def test_transcript_parser_preserves_speakers_and_defaults_unlabeled_lines_to_client():
    assert _parse_transcript("Therapist: What matters?\nClient: I want to change.\nA short reply.") == [
        ("therapist", "What matters?"),
        ("client", "I want to change."),
        ("client", "A short reply."),
    ]


def test_recorded_transcript_escapes_text_and_filters_by_prediction():
    engine = FakeEngine()
    rendered = _render_transcript(engine, "7")
    assert "I want to quit &lt;smoking&gt;." in rendered
    assert "Change Talk" in rendered
    assert "What would you like to change?" in rendered
    assert "Therapist only" not in _render_transcript(engine, "7", talk_filter="Change Talk")


def test_new_analysis_supports_review_corrections_without_overwriting_prediction():
    engine = FakeEngine()
    frame, summary, choices, state, status = _analyze_transcript(
        engine, "Therapist: What matters?\nClient: I want to quit."
    )
    assert frame.loc[1, "Model prediction"] == "Change Talk"
    assert frame.loc[0, "Model prediction"] == "Not classified"
    reviewed, state, status = _save_analysis_review("2", "sustain", state)
    assert reviewed.loc[1, "Model prediction"] == "Change Talk"
    assert reviewed.loc[1, "Manual review"] == "Sustain Talk"
