"""Utterance pools, retrieval and the raw dialogue-state features shared by every agent.

Everything here works on the cached vectors (``data/cache``), never on text, so an episode costs
microseconds. The rows of the cached arrays are the rows of ``utterances.parquet``.

Retrieval (both directions) follows the same idea: an utterance is a good reply to the current turn if
the utterance that *preceded it in its real session* is similar to the current turn. For the therapist we
retrieve among real therapist utterances of the chosen MI act; for the client among real client utterances
of the chosen talk type. Retrieval is restricted to one split, and preferably to the session topic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..data.annomi import ACTS, ROOT, TALK_TYPES

CACHE_DIR = ROOT / "data" / "cache"
N_ACTS, N_TALK = len(ACTS), len(TALK_TYPES)
PCA_DIM = 32


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


@dataclass
class Pool:
    rows: np.ndarray          # row ids into the cached arrays
    label: np.ndarray         # act id (therapist) or talk id (client)
    topic: np.ndarray         # topic string per row
    prev_unit: np.ndarray     # unit embedding of the utterance that preceded each row in its session


class Corpus:
    """Cached AnnoMI vectors plus per-split pools of therapist and client utterances."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.utt = pd.read_parquet(cache_dir / "utterances.parquet")
        emb = np.load(cache_dir / "sent_emb.npy").astype(np.float32)
        self.unit = _unit(emb)
        self.eval_probs = np.load(cache_dir / "eval_probs.npy").astype(np.float32)
        self.eval_feats = np.load(cache_dir / "eval_feats.npy").astype(np.float32)
        head = np.load(cache_dir / "eval_head.npz")
        self.eval_head_w, self.eval_head_b = head["weight"], head["bias"]
        # PCA fitted on training utterances only: compact embedding features for agent observations.
        train = self.utt.split.eq("train").to_numpy()
        self.pca = PCA(n_components=PCA_DIM, random_state=0).fit(emb[train])
        self.pca_emb = (self.pca.transform(emb) / np.sqrt(self.pca.explained_variance_[:1])).astype(np.float32)
        # Embedding of the previous utterance in the same session (zeros at session start).
        prev = np.zeros_like(self.unit)
        same = self.utt.transcript_id.to_numpy()[1:] == self.utt.transcript_id.to_numpy()[:-1]
        prev[1:][same] = self.unit[:-1][same]
        self.prev_unit = prev
        self.talk_id = self.utt.talk_id.fillna(-1).astype(int).to_numpy()
        self.act_id = self.utt.act_id.fillna(-1).astype(int).to_numpy()
        self.n_words = self.utt.n_words.to_numpy()
        self.topics = self.utt.topic.to_numpy()
        self.pools: dict[tuple[str, str], Pool] = {}
        for split in ("train", "validate", "test"):
            for who, lab in (("therapist", self.act_id), ("client", self.talk_id)):
                rows = np.flatnonzero(self.utt.split.eq(split).to_numpy() & self.utt.interlocutor.eq(who).to_numpy())
                rows = rows[lab[rows] >= 0]
                self.pools[(split, who)] = Pool(rows, lab[rows], self.topics[rows], self.prev_unit[rows])

    def topics_of(self, split: str) -> list[str]:
        """Topics with at least 10 client and 10 therapist utterances in the split (playable sessions)."""
        c, t = self.pools[(split, "client")], self.pools[(split, "therapist")]
        ok = [tp for tp in np.unique(c.topic) if (c.topic == tp).sum() >= 10 and (t.topic == tp).sum() >= 10]
        return sorted(ok)

    def retrieve(self, split: str, who: str, label: int, topic: str, query_unit: np.ndarray | None,
                 k: int = 1, exclude: set[int] | None = None, rng: np.random.Generator | None = None,
                 min_topic: int = 3) -> np.ndarray:
        """Top-k utterance rows of the given label whose real preceding turn best matches ``query_unit``.

        Falls back from the session topic to the whole split when the topic has fewer than ``min_topic``
        candidates. With no query (session start) a random sample is returned.
        """
        pool = self.pools[(split, who)]
        mask = pool.label == label
        if exclude:
            mask &= ~np.isin(pool.rows, list(exclude))
        topical = mask & (pool.topic == topic)
        if topical.sum() >= min_topic:
            mask = topical
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return np.array([], dtype=int)
        if query_unit is None or not np.any(query_unit):
            rng = rng or np.random.default_rng()
            return pool.rows[rng.choice(idx, size=min(k, len(idx)), replace=False)]
        sims = pool.prev_unit[idx] @ query_unit
        top = idx[np.argsort(-sims)[:k]]
        return pool.rows[top]


# ------------------------------------------------------------------ raw dialogue state
STATE_DIM = 2 * PCA_DIM + 2 * N_ACTS + 2 * N_TALK + 3


def raw_state(corpus: Corpus, last_therapist: int | None, last_client: int | None, act_counts: np.ndarray,
              last_act: int | None, perceived: np.ndarray | None, perceived_change_ratio: float,
              turn: int, max_turns: int, talk_counts: np.ndarray) -> np.ndarray:
    """Hand-built dialogue-state vector (input of the W4 autoencoder).

    [PCA(last therapist utterance) | PCA(last client utterance) | act histogram | last act one-hot |
     evaluator probabilities of the last client utterance | perceived talk-type histogram |
     perceived change ratio | turn fraction | session-start flag]
    """
    zero = np.zeros(PCA_DIM, dtype=np.float32)
    lt = corpus.pca_emb[last_therapist] if last_therapist is not None else zero
    lc = corpus.pca_emb[last_client] if last_client is not None else zero
    hist = act_counts / max(1.0, act_counts.sum())
    la = np.zeros(N_ACTS, dtype=np.float32)
    if last_act is not None:
        la[last_act] = 1
    p = perceived if perceived is not None else np.zeros(N_TALK, dtype=np.float32)
    th = talk_counts / max(1.0, talk_counts.sum())
    tail = np.array([perceived_change_ratio, turn / max_turns, float(last_client is None)], dtype=np.float32)
    return np.concatenate([lt, lc, hist, la, p, th, tail]).astype(np.float32)


def replay_real_sessions(corpus: Corpus, split: str, max_turns: int = 20) -> pd.DataFrame:
    """Walk the real AnnoMI sessions and record, for every therapist->client exchange, the raw state the
    therapist saw, the act, and the client's response. Used to fit the client-dynamics model (W2), the
    dialogue-state autoencoder (W4), the realism discriminator (W5) and the behaviour-cloning baseline (W1).
    Turn counters are capped at ``max_turns`` so states match the simulator's horizon.
    """
    from ..data.annomi import exchanges
    ex = exchanges(corpus.utt)
    ex = ex[ex.split == split]
    records = []
    for tid, sess in ex.groupby("transcript_id", sort=False):
        act_counts = np.zeros(N_ACTS, dtype=np.float32)
        talk_counts = np.zeros(N_TALK, dtype=np.float32)
        last_t = last_c = last_a = None
        perceived = None
        for k, r in enumerate(sess.itertuples()):
            turn = min(k, max_turns - 1)
            ratio = talk_counts[2] / max(1.0, talk_counts[2] + talk_counts[0])
            state = raw_state(corpus, last_t, last_c, act_counts, last_a, perceived, ratio, turn, max_turns, talk_counts)
            records.append({"transcript_id": tid, "k": k, "topic": r.topic, "mi_quality": r.mi_quality,
                            "state": state, "act": int(r.act_id), "therapist_row": int(r.therapist_row),
                            "client_row": int(r.client_row), "talk": int(r.talk_id)})
            act_counts[int(r.act_id)] += 1
            perceived = corpus.eval_probs[r.client_row]
            talk_counts += perceived
            last_t, last_c, last_a = int(r.therapist_row), int(r.client_row), int(r.act_id)
    return pd.DataFrame(records)
