"""W1 baselines: scripted and classical agents for the three roles.

Every agent follows the interface the rollout uses:

    therapist.act(state: np.ndarray, env) -> int                       (an MI act id)
    client.choose(obs: dict, env) -> int                               (index into obs["cand_rows"])
    evaluator.judge(obs: dict, env) -> (probs: np.ndarray, abstain: bool)
"""

from __future__ import annotations

import pickle

import numpy as np

from ..data.annomi import ACT2ID, ROOT
from ..environment.corpus import N_ACTS
from ..environment.mi_session import CHANGE, SUSTAIN

A = ACT2ID


# ------------------------------------------------------------------ therapists
class RandomTherapist:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, state, env) -> int:
        return int(self.rng.integers(N_ACTS))


class OARSScriptTherapist:
    """Fixed OARS cycle taught in MI courses: Open question, Affirm (other), Reflect, Summarise (other)."""

    name = "oars_script"
    cycle = [A["open_question"], A["simple_reflection"], A["other"], A["complex_reflection"], A["open_question"],
             A["complex_reflection"], A["other"]]

    def act(self, state, env) -> int:
        return self.cycle[env.turn % len(self.cycle)]


class HeuristicMITherapist:
    """Hand-written MI rules: reflect sustain talk, explore with open questions, plan only after change talk,
    never give advice before the client shows readiness."""

    name = "heuristic_mi"

    def act(self, state, env) -> int:
        p = env.last_perceived
        if p is None:
            return A["open_question"]
        if p[SUSTAIN] >= 0.4:
            return A["complex_reflection"]
        if p[CHANGE] >= 0.5:
            return A["planning"] if env.turn >= env.cfg.max_turns // 2 else A["open_question"]
        return A["simple_reflection"] if env.turn % 2 else A["open_question"]


class BehaviourCloningTherapist:
    """Logistic regression imitating high-quality AnnoMI therapists from the dialogue state (phase 1)."""

    name = "behaviour_cloning"

    def __init__(self, sample: bool = True, seed: int = 0):
        with open(ROOT / "checkpoints" / "pretrain" / "behaviour_cloning.pkl", "rb") as f:
            self.model = pickle.load(f)
        self.sample = sample
        self.rng = np.random.default_rng(seed)

    def act(self, state, env) -> int:
        p = self.model.predict_proba(state[None])[0]
        full = np.zeros(N_ACTS)
        full[self.model.classes_] = p
        return int(self.rng.choice(N_ACTS, p=full / full.sum())) if self.sample else int(full.argmax())


# ------------------------------------------------------------------ clients
class CoherentClient:
    """Talks according to its hidden motivation (p_coh), with a random real utterance of that talk type."""

    name = "coherent"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, obs, env) -> int:
        available = [t for t in range(3) if (obs["cand_talk"] == t).any()]
        p = np.array([obs["p_coh"][t] for t in available])
        t = available[int(self.rng.choice(len(available), p=p / p.sum()))]
        return int(self.rng.choice(np.flatnonzero(obs["cand_talk"] == t)))


class ReplayClient:
    """Ignores motivation: talk type drawn from the empirical P(talk | act) of AnnoMI (phase 1 table)."""

    name = "replay"

    def __init__(self, seed: int = 0):
        import json
        m = json.loads((ROOT / "runs" / "pretrain" / "metrics.json").read_text())
        from ..data.annomi import ACTS
        self.table = np.array([m["act_table_p_talk_given_act"][a] for a in ACTS])
        self.rng = np.random.default_rng(seed)

    def choose(self, obs, env) -> int:
        p = self.table[obs["act"]].copy()
        for t in range(3):
            if not (obs["cand_talk"] == t).any():
                p[t] = 0
        t = int(self.rng.choice(3, p=p / p.sum()))
        return int(self.rng.choice(np.flatnonzero(obs["cand_talk"] == t)))


class StubbornClient:
    """Scripted resistant client: sustain talk whenever a sustain candidate exists."""

    name = "stubborn"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def choose(self, obs, env) -> int:
        idx = np.flatnonzero(obs["cand_talk"] == SUSTAIN)
        if len(idx) == 0:
            idx = np.arange(len(obs["cand_rows"]))
        return int(self.rng.choice(idx))


# ------------------------------------------------------------------ evaluators
class FrozenW6Evaluator:
    """The Workshop 6 classifier as is: trusts itself on every utterance."""

    name = "frozen_w6"

    def judge(self, obs, env):
        return obs["w6_probs"], False


class ConfidenceAbstainEvaluator:
    """W6 classifier that sends low-confidence utterances to a human (heuristic threshold)."""

    name = "confidence_abstain"

    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold

    def judge(self, obs, env):
        p = obs["w6_probs"]
        return p, bool(p.max() < self.threshold)


class OracleEvaluator:
    """Reference only: perfect perception (what a human coder would give)."""

    name = "oracle"

    def judge(self, obs, env):
        return np.eye(3, dtype=np.float32)[env.true_talk], False
