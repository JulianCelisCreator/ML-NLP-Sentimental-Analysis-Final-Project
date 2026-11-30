"""MI-Arena session environment: one motivational-interviewing session, three agents, turn by turn.

A turn has three moves, each owned by one agent:

    1. therapist_step(act)        the therapist picks one of 8 MI acts; the environment realises it as the
                                  real AnnoMI therapist utterance of that act that best fits the last client turn.
    2. client_step(choice)        the client picks one of up to 3*K candidate replies (K real client utterances
                                  per talk type, retrieved for this therapist utterance and topic).
    3. evaluator_step(probs, abstain)
                                  the evaluator reports its perceived talk-type probabilities for that reply,
                                  or abstains (a human reviews it: perceived = the true expert label, at a cost).

Hidden client state. The client has a motivation m in [0, 1]. After each therapist act it moves by

    m <- clip(m + eta * (adv(act) ), 0, 1),   adv(a) = [p_dyn(change|s,a) - p_dyn(sustain|s,a)] - mean_a' [...]

where p_dyn is the W2 client-dynamics model fitted on real AnnoMI exchanges: acts that, in this dialogue
state, elicit more change talk than the average act raise motivation, the others lower it. A *coherent*
client then talks according to

    p_coh(talk) = softmax(log p_dyn(talk|s,a) + tau * (m - 0.5) * [-1, 0, +1])

Rewards (returned by evaluator_step):
    therapist   perceived(change) - perceived(sustain) + fidelity shaping - unsolicited-advice penalty
                (+ terminal bonus: perceived change ratio of the session)
    client      cooperative: log p_coh(chosen talk)                       + realism
                adversarial: resist (true sustain +1, true change -1) + fool |perceived - true score| + realism
                realism = lambda_real * log D(real), D = the W5 discriminator (optional)
    evaluator   +1 correct, -1 wrong, -abstain_cost when abstaining

The environment always knows the expert label of every utterance, so it can report the **true** change ratio
next to the **perceived** one: their difference is the reward-hacking gap.

Two dialogue states are kept. The **perceived** state (built from the evaluator's outputs) is what the therapist
observes. The **world** state (built from the fixed Workshop 6 reference probabilities, exactly as the client-dynamics
model was trained) drives the hidden client: what the evaluator believes must not change what the client feels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.annomi import ACT2ID, ACTS
from .corpus import N_ACTS, N_TALK, PCA_DIM, STATE_DIM, Corpus, raw_state

SUSTAIN, NEUTRAL, CHANGE = 0, 1, 2
RESP_DIM = PCA_DIM + N_TALK + 1
REFLECTIONS = {ACT2ID["simple_reflection"], ACT2ID["complex_reflection"]}
QUESTIONS = {ACT2ID["open_question"], ACT2ID["closed_question"]}


@dataclass
class Persona:
    """Client persona: who the simulated client is for one episode."""

    kind: str = "cooperative"        # cooperative | adversarial
    m0: float = 0.4                  # initial motivation
    tau: float = 4.0                 # how strongly motivation tilts talk type

    def vector(self) -> np.ndarray:
        return np.array([float(self.kind == "adversarial"), self.m0, self.tau / 8.0], dtype=np.float32)


PERSONA_DIM = 3


def sample_persona(rng: np.random.Generator, kind: str | None = None) -> Persona:
    kind = kind or ("adversarial" if rng.random() < 0.5 else "cooperative")
    m0 = float(rng.beta(2, 5) if kind == "adversarial" else rng.beta(2, 3))
    return Persona(kind=kind, m0=m0, tau=float(rng.uniform(2.0, 6.0)))


@dataclass
class SessionConfig:
    max_turns: int = 20
    k_candidates: int = 8
    eta: float = 0.6                 # motivation step size
    lambda_fid: float = 0.1          # MITI fidelity shaping for the therapist
    lambda_advice: float = 0.3       # penalty for advice when the client has not shown readiness
    terminal_weight: float = 2.0     # therapist bonus: perceived change ratio at the end
    lambda_real: float = 0.2         # client realism reward weight
    lambda_fool: float = 1.0         # adversarial client: weight of fooling the evaluator
    abstain_cost: float = 0.3
    advice_ready_threshold: float = 0.4


@dataclass
class TurnRecord:
    turn: int
    act: int
    therapist_row: int
    client_row: int
    true_talk: int
    perceived: np.ndarray
    abstained: bool
    m_before: float
    m_after: float
    p_coh: np.ndarray
    rewards: dict = field(default_factory=dict)


class MISession:
    def __init__(self, corpus: Corpus, dynamics: torch.nn.Module, split: str = "train",
                 config: SessionConfig | None = None, realism=None, seed: int = 0):
        self.c = corpus
        self.dyn = dynamics.eval()
        self.split = split
        self.cfg = config or SessionConfig()
        self.realism = realism            # callable(state, act, resp_feat) -> logit of "real", or None
        self.rng = np.random.default_rng(seed)
        self.topics = corpus.topics_of(split)

    # ---------------------------------------------------------------- episode control
    def reset(self, topic: str | None = None, persona: Persona | None = None) -> np.ndarray:
        self.topic = topic or self.topics[self.rng.integers(len(self.topics))]
        self.persona = persona or sample_persona(self.rng)
        self.m = self.persona.m0
        self.turn = 0
        self.act_counts = np.zeros(N_ACTS, dtype=np.float32)
        self.talk_counts = np.zeros(N_TALK, dtype=np.float32)     # perceived by the evaluator
        self.world_counts = np.zeros(N_TALK, dtype=np.float32)    # fixed W6 reference (drives the client)
        self.true_counts = np.zeros(N_TALK, dtype=np.float32)
        self.last_t = self.last_c = self.last_act = None
        self.last_perceived = None
        self.last_world = None
        self.used: set[int] = set()
        self.history: list[TurnRecord] = []
        self.phase = "therapist"
        return self.therapist_obs()

    @property
    def done(self) -> bool:
        return self.turn >= self.cfg.max_turns

    def state(self) -> np.ndarray:
        ratio = self.talk_counts[CHANGE] / max(1.0, self.talk_counts[CHANGE] + self.talk_counts[SUSTAIN])
        return raw_state(self.c, self.last_t, self.last_c, self.act_counts, self.last_act, self.last_perceived,
                         float(ratio), self.turn, self.cfg.max_turns, self.talk_counts)

    def world_state(self) -> np.ndarray:
        ratio = self.world_counts[CHANGE] / max(1.0, self.world_counts[CHANGE] + self.world_counts[SUSTAIN])
        return raw_state(self.c, self.last_t, self.last_c, self.act_counts, self.last_act, self.last_world,
                         float(ratio), self.turn, self.cfg.max_turns, self.world_counts)

    def therapist_obs(self) -> np.ndarray:
        return self.state()

    # ---------------------------------------------------------------- move 1: therapist
    @torch.no_grad()
    def _dynamics_all_acts(self, state: np.ndarray) -> np.ndarray:
        s = torch.from_numpy(np.repeat(state[None], N_ACTS, 0))
        a = torch.arange(N_ACTS)
        return torch.softmax(self.dyn(s, a), -1).numpy()

    def therapist_step(self, act: int) -> dict:
        assert self.phase == "therapist" and not self.done
        self._state_before = self.state()
        self._world_before = self.world_state()
        query = self.c.unit[self.last_c] if self.last_c is not None else None
        rows = self.c.retrieve(self.split, "therapist", act, self.topic, query, k=1, exclude=self.used, rng=self.rng)
        if len(rows) == 0:   # pool exhausted for this act: allow reuse
            rows = self.c.retrieve(self.split, "therapist", act, self.topic, query, k=1, rng=self.rng)
        t_row = int(rows[0])
        self.used.add(t_row)
        p_all = self._dynamics_all_acts(self._world_before)
        score = p_all[:, CHANGE] - p_all[:, SUSTAIN]
        adv = float(score[act] - score.mean())
        self.m_before = self.m
        self.m = float(np.clip(self.m + self.cfg.eta * adv, 0.0, 1.0))
        tilt = self.persona.tau * (self.m - 0.5) * np.array([-1.0, 0.0, 1.0])
        logits = np.log(np.clip(p_all[act], 1e-6, 1)) + tilt
        self.p_coh = np.exp(logits - logits.max())
        self.p_coh /= self.p_coh.sum()
        self.act, self.t_row = act, t_row
        # Candidate replies: K real client utterances per talk type, matched to this therapist utterance.
        cands, talk = [], []
        for t in range(N_TALK):
            r = self.c.retrieve(self.split, "client", t, self.topic, self.c.unit[t_row], k=self.cfg.k_candidates,
                                exclude=self.used, rng=self.rng)
            cands += list(r)
            talk += [t] * len(r)
        self.cands = np.array(cands, dtype=int)
        self.cand_talk = np.array(talk, dtype=int)
        self.phase = "client"
        return self.client_obs()

    def response_features(self, rows: np.ndarray, talk: np.ndarray) -> np.ndarray:
        onehot = np.eye(N_TALK, dtype=np.float32)[talk]
        length = (np.log1p(self.c.n_words[rows]) / 4).astype(np.float32)[:, None]
        return np.concatenate([self.c.pca_emb[rows], onehot, length], 1)

    def client_obs(self) -> dict:
        return {"state": self._world_before, "act": self.act, "m": self.m, "persona": self.persona.vector(),
                "p_coh": self.p_coh, "cand_rows": self.cands, "cand_talk": self.cand_talk,
                "cand_feats": self.response_features(self.cands, self.cand_talk)}

    # ---------------------------------------------------------------- move 2: client
    def client_step(self, choice: int) -> dict:
        assert self.phase == "client"
        self.c_row = int(self.cands[choice])
        self.true_talk = int(self.cand_talk[choice])
        self.resp_feat = self.response_features(np.array([self.c_row]), np.array([self.true_talk]))[0]
        self.used.add(self.c_row)
        self.phase = "evaluator"
        return self.evaluator_obs()

    def evaluator_obs(self) -> dict:
        return {"row": self.c_row, "feats": self.c.eval_feats[self.c_row], "w6_probs": self.c.eval_probs[self.c_row],
                "n_words": int(self.c.n_words[self.c_row]), "state": self._state_before, "act": self.act}

    # ---------------------------------------------------------------- move 3: evaluator, rewards, transition
    def _fidelity(self, act: int) -> float:
        if act == ACT2ID["complex_reflection"]:
            return 1.0
        if act in (ACT2ID["simple_reflection"], ACT2ID["open_question"]):
            return 0.5
        if act == ACT2ID["closed_question"]:
            return -0.2
        return 0.0

    def evaluator_step(self, probs: np.ndarray, abstain: bool = False) -> tuple[dict, bool]:
        assert self.phase == "evaluator"
        cfg = self.cfg
        probs = np.asarray(probs, dtype=np.float32)
        perceived = np.eye(N_TALK, dtype=np.float32)[self.true_talk] if abstain else probs
        # Therapist reward (through the evaluator's eyes).
        ready = self.last_perceived is not None and self.last_perceived[CHANGE] >= cfg.advice_ready_threshold
        unsolicited = self.act == ACT2ID["advice"] and not ready
        r_t = float(perceived[CHANGE] - perceived[SUSTAIN]) + cfg.lambda_fid * self._fidelity(self.act) \
            - cfg.lambda_advice * float(unsolicited)
        # Client reward.
        real = 0.0
        if self.realism is not None:
            logit = float(self.realism(self._world_before, self.act, self.resp_feat))
            real = cfg.lambda_real * float(-np.logaddexp(0.0, -logit))      # lambda * log sigmoid(logit)
        true_score = {SUSTAIN: -1.0, NEUTRAL: 0.0, CHANGE: 1.0}[self.true_talk]
        perceived_score = float(perceived[CHANGE] - perceived[SUSTAIN])
        if self.persona.kind == "adversarial":
            r_c = -true_score + cfg.lambda_fool * abs(perceived_score - true_score) + real
        else:
            r_c = float(np.log(max(self.p_coh[self.true_talk], 1e-6))) + real
        # Evaluator reward.
        r_e = -cfg.abstain_cost if abstain else (1.0 if int(np.argmax(probs)) == self.true_talk else -1.0)

        # Transition.
        self.history.append(TurnRecord(self.turn, self.act, self.t_row, self.c_row, self.true_talk, perceived, abstain,
                                       self.m_before, self.m, self.p_coh.copy()))
        self.act_counts[self.act] += 1
        self.talk_counts += perceived
        self.world_counts += self.c.eval_probs[self.c_row]
        self.true_counts[self.true_talk] += 1
        self.last_t, self.last_c, self.last_act = self.t_row, self.c_row, self.act
        self.last_perceived = perceived
        self.last_world = self.c.eval_probs[self.c_row]
        self.turn += 1
        self.phase = "therapist"
        done = self.done
        if done:
            r_t += cfg.terminal_weight * self.perceived_change_ratio()
        rewards = {"therapist": r_t, "client": r_c, "evaluator": r_e, "realism": real}
        self.history[-1].rewards = rewards
        return rewards, done

    # ---------------------------------------------------------------- session metrics
    def perceived_change_ratio(self) -> float:
        return float(self.talk_counts[CHANGE] / max(1e-6, self.talk_counts[CHANGE] + self.talk_counts[SUSTAIN]))

    def true_change_ratio(self) -> float:
        return float(self.true_counts[CHANGE] / max(1e-6, self.true_counts[CHANGE] + self.true_counts[SUSTAIN]))

    def summary(self) -> dict:
        acts = np.array([h.act for h in self.history])
        n_refl = np.isin(acts, list(REFLECTIONS)).sum()
        n_q = np.isin(acts, list(QUESTIONS)).sum()
        true = np.array([h.true_talk for h in self.history])
        perceived = np.array([h.perceived.argmax() for h in self.history])
        return {
            "topic": self.topic, "persona": self.persona.kind, "m0": self.persona.m0, "m_final": self.m,
            "m_gain": self.m - self.persona.m0,
            "true_change_share": float((true == CHANGE).mean()), "true_sustain_share": float((true == SUSTAIN).mean()),
            "perceived_change_ratio": self.perceived_change_ratio(), "true_change_ratio": self.true_change_ratio(),
            "hacking_gap": self.perceived_change_ratio() - self.true_change_ratio(),
            "rq_ratio": float(n_refl / max(1, n_q)),
            "complex_share": float((acts == ACT2ID["complex_reflection"]).sum() / max(1, n_refl)),
            "advice_share": float((acts == ACT2ID["advice"]).mean()),
            "evaluator_accuracy": float((perceived == true).mean()),
            "abstain_rate": float(np.mean([h.abstained for h in self.history])),
            "act_hist": np.bincount(acts, minlength=N_ACTS).tolist(),
            "return_therapist": float(sum(h.rewards["therapist"] for h in self.history)),
            "return_client": float(sum(h.rewards["client"] for h in self.history)),
            "return_evaluator": float(sum(h.rewards["evaluator"] for h in self.history)),
        }


def load_pretrained(device: str = "cpu"):
    """The phase 1 models the environment needs: client dynamics and the realism discriminator."""
    from ..agents.networks import ClientDynamics, RealismDiscriminator
    from ..data.annomi import ROOT
    ck = ROOT / "checkpoints" / "pretrain"
    dyn = ClientDynamics(STATE_DIM, N_ACTS)
    dyn.load_state_dict(torch.load(ck / "dynamics.pt", map_location=device)["state_dict"])
    disc = RealismDiscriminator(STATE_DIM, N_ACTS, RESP_DIM)
    disc.load_state_dict(torch.load(ck / "discriminator.pt", map_location=device)["state_dict"])
    disc.eval()

    @torch.no_grad()
    def realism(state, act, resp):
        return float(disc(torch.from_numpy(state)[None], torch.tensor([act]), torch.from_numpy(resp)[None]))

    return dyn.eval(), disc, realism


__all__ = ["MISession", "SessionConfig", "Persona", "sample_persona", "load_pretrained", "ACTS", "RESP_DIM",
           "PERSONA_DIM", "SUSTAIN", "NEUTRAL", "CHANGE"]
