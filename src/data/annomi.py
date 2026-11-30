"""AnnoMI utterances for MI-Arena: one table with text, speaker, labels, therapist act and split.

AnnoMI (Wu et al., ICASSP 2022; Future Internet 2023) holds 133 transcribed motivational-interviewing
sessions annotated by MI experts. We use:

* the client **talk type** (change / neutral / sustain) of every client utterance;
* a single **therapist act** per therapist utterance, derived from the full release's behaviour codes
  (an utterance can contain several codes; we keep the most MI-informative one, reflection > question >
  input > other, and split reflections and questions by subtype):

      open_question, closed_question, simple_reflection, complex_reflection,
      information, advice, planning (negotiation + options, merged: only 38 + 16 utterances), other

* the **same transcript-level split** as Workshop 6 (``splits/annomi_transcript_splits.json``), so the
  Workshop 6 evaluator never saw the validation and test sessions.

    python -m src.data.annomi      # downloads the CSVs and prints a summary
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "annomi" / "raw"
SPLITS_FILE = ROOT / "splits" / "annomi_transcript_splits.json"
BASE_URL = "https://raw.githubusercontent.com/uccollab/AnnoMI/main/"

TALK_TYPES = ("sustain", "neutral", "change")
TALK2ID = {t: i for i, t in enumerate(TALK_TYPES)}
ACTS = ("open_question", "closed_question", "simple_reflection", "complex_reflection",
        "information", "advice", "planning", "other")
ACT2ID = {a: i for i, a in enumerate(ACTS)}
SPLIT_NAMES = ("train", "validate", "test")


def download(raw_dir: Path = RAW_DIR) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name in ("AnnoMI-simple.csv", "AnnoMI-full.csv"):
        if not (raw_dir / name).exists():
            urllib.request.urlretrieve(BASE_URL + name, raw_dir / name)


def _act_of(row) -> str:
    """Single MI act of a therapist utterance from the full release's codes."""
    if str(row.reflection_exists) == "True":
        return "complex_reflection" if str(row.reflection_subtype) == "complex" else "simple_reflection"
    if str(row.question_exists) == "True":
        return "open_question" if str(row.question_subtype) == "open" else "closed_question"
    if str(row.therapist_input_exists) == "True":
        sub = str(row.therapist_input_subtype)
        if sub in ("negotiation", "options"):
            return "planning"
        return sub if sub in ("information", "advice") else "information"
    return "other"


def load_utterances(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """All 9,699 utterances in dialogue order with labels, act and split.

    Columns: transcript_id, utterance_id, turn (0..n-1 within the session), interlocutor, topic, mi_quality,
    text, talk_type / talk_id (client rows), act / act_id (therapist rows), split, n_words.
    Labels come from the simple release (one label per utterance); therapist acts from the full release
    (first annotator of each utterance; 7 transcripts were annotated by several experts).
    """
    download(raw_dir)
    simple = pd.read_csv(raw_dir / "AnnoMI-simple.csv")
    full = pd.read_csv(raw_dir / "AnnoMI-full.csv")
    keys = ["transcript_id", "utterance_id"]
    full = full.sort_values(keys + ["annotator_id"]).drop_duplicates(keys)
    acts = full[full.interlocutor == "therapist"].set_index(keys).apply(_act_of, axis=1).rename("act")

    df = simple.sort_values(keys).reset_index(drop=True)
    df["topic"] = df["topic"].str.strip().str.lower()
    df["text"] = df["utterance_text"].astype(str).str.strip()
    df = df.join(acts, on=keys)
    is_client = df.interlocutor.eq("client")
    df["talk_type"] = df.client_talk_type.where(is_client)
    df["talk_id"] = df.talk_type.map(TALK2ID).astype("Int64")
    df["act_id"] = df.act.map(ACT2ID).astype("Int64")
    df["turn"] = df.groupby("transcript_id").cumcount()
    splits = {int(k): v for k, v in json.loads(SPLITS_FILE.read_text()).items()}
    df["split"] = df.transcript_id.map(splits)
    df["n_words"] = df.text.str.split().str.len()
    cols = ["transcript_id", "utterance_id", "turn", "interlocutor", "topic", "mi_quality", "text",
            "talk_type", "talk_id", "act", "act_id", "split", "n_words"]
    return df[cols]


def exchanges(df: pd.DataFrame) -> pd.DataFrame:
    """(therapist utterance -> next client utterance) pairs: the unit the environment simulates.

    Consecutive same-speaker utterances are kept as they are; a pair is formed whenever a therapist
    utterance is immediately followed by a client utterance in the same session.
    """
    nxt = df.groupby("transcript_id").shift(-1)
    mask = df.interlocutor.eq("therapist") & nxt.interlocutor.eq("client")
    t = df[mask]
    c = df.loc[t.index + 1]
    out = pd.DataFrame({
        "transcript_id": t.transcript_id.to_numpy(), "turn": t.turn.to_numpy(), "topic": t.topic.to_numpy(),
        "mi_quality": t.mi_quality.to_numpy(), "split": t.split.to_numpy(),
        "therapist_row": t.index.to_numpy(), "client_row": c.index.to_numpy(),
        "act": t.act.to_numpy(), "act_id": t.act_id.to_numpy(),
        "talk_type": c.talk_type.to_numpy(), "talk_id": c.talk_id.to_numpy(),
    })
    return out


if __name__ == "__main__":
    u = load_utterances()
    print(f"{len(u):,} utterances, {u.transcript_id.nunique()} sessions")
    print(pd.crosstab(u.split, u.interlocutor))
    print("therapist acts:\n", u.act.value_counts().to_string())
    ex = exchanges(u)
    print(f"{len(ex):,} therapist->client exchanges")
    print(pd.crosstab(ex.act, ex.talk_type, normalize="index").round(2).reindex(columns=list(TALK_TYPES)).to_string())
