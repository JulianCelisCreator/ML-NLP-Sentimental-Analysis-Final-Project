"""The three learning agents of MI-Arena (deep learning + reinforcement learning each).

* DQNTherapist     Double DQN with experience replay and a target network (W3) over the 8 MI acts. It observes
                   the perceived dialogue state compressed by the W4 autoencoder (16-d), or the raw 89-d state in
                   the "no autoencoder" ablation.
* PPOClient        Proximal Policy Optimisation with a pointer-style actor: it scores every candidate reply
                   (real AnnoMI utterance features) given its context (world state, therapist act, persona,
                   hidden motivation) and samples one. A value head on the context is the critic.
* AdaptiveEvaluator  The W6 talk-type head (768 -> 3, initialised from the Workshop 6 checkpoint) adapted online on
                   audited utterances, plus a neural contextual bandit that decides to trust the classifier or to
                   abstain (send the utterance to a human coder). Only audited or abstained utterances reveal the
                   true label, as in real supervision.
"""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
import torch
from torch import nn

from ..data.annomi import ROOT
from ..environment.corpus import N_ACTS, N_TALK, PCA_DIM, STATE_DIM
from ..environment.mi_session import PERSONA_DIM, RESP_DIM
from .networks import StateAutoencoder, mlp


class StateEncoder:
    """Frozen W4 autoencoder (or identity for the ablation) mapping the raw 89-d state to the agents' input."""

    def __init__(self, use_ae: bool = True):
        self.use_ae = use_ae
        if use_ae:
            ck = torch.load(ROOT / "checkpoints" / "pretrain" / "autoencoder.pt", map_location="cpu")
            self.ae = StateAutoencoder(STATE_DIM, ck["latent"])
            self.ae.load_state_dict(ck["state_dict"])
            self.ae.eval()
            self.dim = ck["latent"]
        else:
            self.dim = STATE_DIM

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not self.use_ae:
            return x.astype(np.float32)
        return self.ae.encode(torch.from_numpy(np.atleast_2d(x).astype(np.float32))).numpy().squeeze(0)


# ====================================================================== therapist
class DQNTherapist:
    name = "dqn"

    def __init__(self, encoder: StateEncoder, hidden: int = 128, lr: float = 5e-4, gamma: float = 0.95,
                 buffer: int = 100_000, batch: int = 128, eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 60_000, target_sync: int = 1000, extra_features: bool = True, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.enc = encoder
        self.extra = extra_features
        in_dim = encoder.dim + 1 + (STATE_DIM - 2 * PCA_DIM if extra_features else 0)
        self.q = mlp([in_dim, N_ACTS]) if hidden == 0 else mlp([in_dim, hidden, hidden, N_ACTS])
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.batch, self.target_sync = gamma, batch, target_sync
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay_steps
        self.buffer = deque(maxlen=buffer)
        self.steps = 0
        self.training = True
        self.losses: list[float] = []

    def features(self, state: np.ndarray, env) -> np.ndarray:
        # W4-encoded state + the turn fraction; with extra_features also the 25 non-embedding entries of the raw state
        # (act history, last act, evaluator probabilities, perceived talk histogram), which the autoencoder compresses
        # together with the 64 embedding dimensions and partly loses.
        parts = [self.enc(state), [env.turn / env.cfg.max_turns]]
        if self.extra:
            parts.append(state[2 * PCA_DIM:])
        return np.concatenate(parts).astype(np.float32)

    @property
    def epsilon(self) -> float:
        frac = min(1.0, self.steps / self.eps_decay)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    @torch.no_grad()
    def q_values(self, feats: np.ndarray) -> np.ndarray:
        return self.q(torch.from_numpy(feats)[None]).numpy()[0]

    def act(self, state, env) -> int:
        feats = self.features(state, env)
        self._last_feats = feats
        if self.training and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTS))
        return int(self.q_values(feats).argmax())

    def observe(self, act: int, reward: float, next_state: np.ndarray, done: bool, env) -> None:
        if not self.training:
            return
        nxt = self.features(next_state, env)
        self.buffer.append((self._last_feats, act, reward, nxt, float(done)))
        self.steps += 1
        if len(self.buffer) >= self.batch:
            self._update()
        if self.steps % self.target_sync == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def _update(self) -> None:
        idx = self.rng.integers(len(self.buffer), size=self.batch)
        s, a, r, s2, d = zip(*(self.buffer[i] for i in idx))
        s, s2 = torch.from_numpy(np.stack(s)), torch.from_numpy(np.stack(s2))
        a = torch.tensor(a)
        r, d = torch.tensor(r, dtype=torch.float32), torch.tensor(d)
        with torch.no_grad():
            a_star = self.q(s2).argmax(1, keepdim=True)                    # Double DQN: online picks,
            y = r + self.gamma * (1 - d) * self.q_target(s2).gather(1, a_star).squeeze(1)   # target evaluates
        q = self.q(s).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        self.losses.append(loss.item())

    def state_dict(self) -> dict:
        return {"q": self.q.state_dict(), "steps": self.steps, "use_ae": self.enc.use_ae, "extra": self.extra}

    def load_state_dict(self, sd: dict) -> None:
        self.q.load_state_dict(sd["q"])
        self.q_target.load_state_dict(sd["q"])
        self.steps = sd.get("steps", 0)


# ====================================================================== client
MAX_CANDS = 3 * 8


class _ClientNet(nn.Module):
    def __init__(self, ctx_dim: int, hidden: int = 128):
        super().__init__()
        self.scorer = mlp([ctx_dim + RESP_DIM, hidden, 64, 1])
        self.value = mlp([ctx_dim, 64, 1])

    def forward(self, ctx: torch.Tensor, cands: torch.Tensor, mask: torch.Tensor):
        n = cands.shape[1]
        x = torch.cat([ctx[:, None, :].expand(-1, n, -1), cands], -1)
        logits = self.scorer(x).squeeze(-1).masked_fill(~mask, -1e9)
        return logits, self.value(ctx).squeeze(-1)


class PPOClient:
    name = "ppo"

    def __init__(self, encoder: StateEncoder, lr: float = 3e-4, gamma: float = 0.95, lam: float = 0.95,
                 clip: float = 0.2, epochs: int = 4, entropy: float = 0.01, batch_episodes: int = 16, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.enc = encoder
        self.ctx_dim = encoder.dim + N_ACTS + PERSONA_DIM + 1
        self.net = _ClientNet(self.ctx_dim)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip, self.epochs, self.entropy = gamma, lam, clip, epochs, entropy
        self.batch_episodes = batch_episodes
        self.training = True
        self.episodes: list[list[dict]] = []
        self.current: list[dict] = []
        self.stats: dict = {}

    def _inputs(self, obs: dict):
        ctx = np.concatenate([self.enc(obs["state"]), np.eye(N_ACTS, dtype=np.float32)[obs["act"]],
                              obs["persona"], [obs["m"]]]).astype(np.float32)
        feats = np.zeros((MAX_CANDS, RESP_DIM), dtype=np.float32)
        n = len(obs["cand_rows"])
        feats[:n] = obs["cand_feats"]
        mask = np.zeros(MAX_CANDS, dtype=bool)
        mask[:n] = True
        return ctx, feats, mask

    def choose(self, obs, env) -> int:
        ctx, feats, mask = self._inputs(obs)
        with torch.no_grad():
            logits, value = self.net(torch.from_numpy(ctx)[None], torch.from_numpy(feats)[None], torch.from_numpy(mask)[None])
        probs = torch.softmax(logits, -1).numpy()[0]
        a = int(self.rng.choice(MAX_CANDS, p=probs / probs.sum())) if self.training else int(probs.argmax())
        if self.training:
            self.current.append({"ctx": ctx, "feats": feats, "mask": mask, "a": a,
                                 "logp": float(np.log(probs[a] + 1e-12)), "v": float(value)})
        return a

    def record(self, reward: float, done: bool) -> None:
        if not self.training or not self.current:
            return
        self.current[-1]["r"] = reward
        if done:
            self.episodes.append(self.current)
            self.current = []
            if len(self.episodes) >= self.batch_episodes:
                self._update()
                self.episodes = []

    def _update(self) -> None:
        ctx, feats, mask, acts, logp_old, adv, ret = [], [], [], [], [], [], []
        for ep in self.episodes:
            r = np.array([t["r"] for t in ep], dtype=np.float32)
            v = np.array([t["v"] for t in ep] + [0.0], dtype=np.float32)
            gae, advs = 0.0, np.zeros_like(r)
            for i in reversed(range(len(r))):
                delta = r[i] + self.gamma * v[i + 1] - v[i]
                gae = delta + self.gamma * self.lam * gae
                advs[i] = gae
            adv.append(advs)
            ret.append(advs + v[:-1])
            for t in ep:
                ctx.append(t["ctx"]); feats.append(t["feats"]); mask.append(t["mask"])
                acts.append(t["a"]); logp_old.append(t["logp"])
        ctx, feats, mask = map(lambda x: torch.from_numpy(np.stack(x)), (ctx, feats, mask))
        acts, logp_old = torch.tensor(acts), torch.tensor(logp_old)
        adv, ret = torch.from_numpy(np.concatenate(adv)), torch.from_numpy(np.concatenate(ret))
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(acts)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 128):
                b = perm[i:i + 128]
                logits, value = self.net(ctx[b], feats[b], mask[b])
                logp_all = torch.log_softmax(logits, -1)
                logp = logp_all.gather(1, acts[b][:, None]).squeeze(1)
                ratio = torch.exp(logp - logp_old[b])
                surr = torch.min(ratio * adv[b], torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * adv[b])
                ent = -(torch.softmax(logits, -1) * logp_all.masked_fill(~mask[b], 0)).sum(-1).mean()
                loss = -surr.mean() + 0.5 * ((value - ret[b]) ** 2).mean() - self.entropy * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
        self.stats = {"entropy": float(ent), "value_loss": float(((value - ret[b]) ** 2).mean())}

    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "use_ae": self.enc.use_ae}

    def load_state_dict(self, sd: dict) -> None:
        self.net.load_state_dict(sd["net"])


# ====================================================================== evaluator
class AdaptiveEvaluator:
    name = "adaptive"
    TRUST, ABSTAIN = 0, 1

    def __init__(self, corpus, lr_head: float = 5e-5, lr_bandit: float = 1e-3, audit_rate: float = 0.1,
                 eps: float = 0.1, adapt_head: bool = True, use_bandit: bool = True, anchor: float = 1.0,
                 rehearsal: float = 0.5, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.head = nn.Linear(corpus.eval_head_w.shape[1], N_TALK)
        with torch.no_grad():
            self.head.weight.copy_(torch.from_numpy(corpus.eval_head_w))
            self.head.bias.copy_(torch.from_numpy(corpus.eval_head_b))
        self.opt_head = torch.optim.Adam(self.head.parameters(), lr=lr_head)
        # Anti-drift: an L2 anchor to the Workshop 6 weights, and rehearsal of labelled training-split utterances mixed
        # into every update (the first run's head drifted to "everything is sustain" auditing a resistant population).
        self.w0 = [t.detach().clone() for t in self.head.parameters()]
        self.anchor, self.rehearsal = anchor, rehearsal
        tr = np.flatnonzero(corpus.utt.split.eq("train").to_numpy() & (corpus.talk_id >= 0))
        self.rehearse_x = corpus.eval_feats[tr]
        self.rehearse_y = corpus.talk_id[tr]
        self.bandit = mlp([5, 32, 2])
        self.opt_bandit = torch.optim.Adam(self.bandit.parameters(), lr=lr_bandit)
        self.audit_rate, self.eps = audit_rate, eps
        self.adapt_head, self.use_bandit = adapt_head, use_bandit
        self.training = True
        self.labelled: deque = deque(maxlen=5000)
        self.n_revealed = 0

    @staticmethod
    def context(p: np.ndarray, n_words: int) -> np.ndarray:
        ps = np.sort(p)
        ent = float(-(p * np.log(p + 1e-12)).sum())
        return np.array([ps[-1], ps[-1] - ps[-2], ent, np.log1p(n_words) / 4, p[2] - p[0]], dtype=np.float32)

    def judge(self, obs, env):
        with torch.no_grad():
            p = torch.softmax(self.head(torch.from_numpy(obs["feats"])), -1).numpy()
        self._ctx = self.context(p, obs["n_words"])
        self._feats = obs["feats"]
        if not self.use_bandit:
            action = self.TRUST
        elif self.training and self.rng.random() < self.eps:
            action = int(self.rng.integers(2))
        else:
            with torch.no_grad():
                action = int(self.bandit(torch.from_numpy(self._ctx)[None]).argmax())
        self._action, self._probs = action, p
        return p, action == self.ABSTAIN

    def learn(self, true_label: int, reward: float) -> None:
        """Called after the evaluator step. The true label is only *used* when it is revealed: on abstention
        (a human coded it) or for a random audit sample (a supervisor double-codes it)."""
        if not self.training:
            return
        audited = self._action == self.ABSTAIN or self.rng.random() < self.audit_rate
        if not audited:
            return
        self.n_revealed += 1
        if self.use_bandit:
            q = self.bandit(torch.from_numpy(self._ctx)[None])[0, self._action]
            loss = (q - reward) ** 2
            self.opt_bandit.zero_grad()
            loss.backward()
            self.opt_bandit.step()
            if self._action == self.ABSTAIN:   # counterfactual: what trusting would have earned
                cf = 1.0 if int(self._probs.argmax()) == true_label else -1.0
                q = self.bandit(torch.from_numpy(self._ctx)[None])[0, self.TRUST]
                loss = (q - cf) ** 2
                self.opt_bandit.zero_grad()
                loss.backward()
                self.opt_bandit.step()
        if self.adapt_head:
            self.labelled.append((self._feats, true_label))
            if len(self.labelled) >= 32 and self.n_revealed % 8 == 0:
                n_rehearse = int(64 * self.rehearsal)
                idx = self.rng.integers(len(self.labelled), size=64 - n_rehearse)
                ridx = self.rng.integers(len(self.rehearse_y), size=n_rehearse)
                x = torch.from_numpy(np.concatenate([np.stack([self.labelled[i][0] for i in idx]), self.rehearse_x[ridx]]))
                y = torch.tensor(np.concatenate([[self.labelled[i][1] for i in idx], self.rehearse_y[ridx]]))
                loss = nn.functional.cross_entropy(self.head(x), y)
                loss = loss + self.anchor * sum(((w - w0) ** 2).sum() for w, w0 in zip(self.head.parameters(), self.w0))
                self.opt_head.zero_grad()
                loss.backward()
                self.opt_head.step()

    def state_dict(self) -> dict:
        return {"head": self.head.state_dict(), "bandit": self.bandit.state_dict()}

    def load_state_dict(self, sd: dict) -> None:
        self.head.load_state_dict(sd["head"])
        self.bandit.load_state_dict(sd["bandit"])


class ClientPair:
    """Two separate PPO client agents, one per persona, behind the single-client interface.

    A shared persona-conditioned network collapsed to "always sustain" for both personas in the first full run: the
    adversarial reward (+1 per sustain utterance plus the fooling bonus) dominated the cooperative one. Separate
    networks give the two client types their own policies, as the brief's "2-3 distinct agent types" suggests.
    """

    name = "ppo_pair"

    def __init__(self, encoder: StateEncoder, seed: int = 0, **kw):
        self.agents = {"cooperative": PPOClient(encoder, seed=seed, **kw),
                       "adversarial": PPOClient(encoder, seed=seed + 1, **kw)}
        self._active = self.agents["cooperative"]

    @property
    def training(self) -> bool:
        return self.agents["cooperative"].training

    @training.setter
    def training(self, flag: bool) -> None:
        for a in self.agents.values():
            a.training = flag

    def choose(self, obs, env) -> int:
        self._active = self.agents[env.persona.kind]
        return self._active.choose(obs, env)

    def record(self, reward: float, done: bool) -> None:
        self._active.record(reward, done)

    def state_dict(self) -> dict:
        return {"pair": {k: a.state_dict() for k, a in self.agents.items()}, "use_ae": self.agents["cooperative"].enc.use_ae}

    def load_state_dict(self, sd: dict) -> None:
        if "pair" in sd:
            for k, a in self.agents.items():
                a.load_state_dict(sd["pair"][k])
        else:                                   # a single shared client checkpoint (first run)
            for a in self.agents.values():
                a.load_state_dict(sd)
