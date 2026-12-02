"""'Watch the agents' tab of the LUMA demo: a simulated session between trained or scripted agents, played turn by turn.

No human is involved: the therapist, the client and the evaluator are agents, exactly as in training and evaluation
(the same MISession environment and agents as `src.evaluate`). The view shows what each agent does and, side by side,
the expert label of every client sentence and the label the evaluator perceived, so the reward-hacking gap and the
learned strategies are visible live.
"""

from __future__ import annotations

import html
import time

import numpy as np
import pandas as pd

from ..agents.baselines import (CoherentClient, FrozenW6Evaluator, HeuristicMITherapist, OracleEvaluator,
                                RandomTherapist, StubbornClient)
from ..data.annomi import ACTS, ROOT
from ..environment.mi_session import MISession, Persona, SessionConfig, load_pretrained
from ..evaluate import load_agents, load_evaluator

RUN = ROOT / "runs" / "train" / "arena_s42"
TALK = ["sustain", "neutral", "change"]
THERAPISTS = ["DQN (best checkpoint)", "DQN (last checkpoint)", "Heuristic MI rules", "Random acts"]
CLIENTS = ["Cooperative PPO client", "Adversarial PPO client", "Coherent scripted client", "Stubborn scripted client"]
EVALUATORS = ["Frozen W6 classifier", "Adaptive evaluator (audits)", "Oracle (expert labels)"]
SPLITS = {"Test sessions (unseen)": "test", "Validation sessions": "validate", "Training sessions": "train"}


class ArenaView:
    """Loads the agents of one training run once and plays sessions on demand."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.dyn, _, self.realism = load_pretrained()
        self.dqn_best, self.clients, _ = load_agents(RUN, "best")
        self.dqn_final, _, _ = load_agents(RUN)
        self.adaptive = load_evaluator(corpus, RUN)
        self.envs = {s: MISession(corpus, self.dyn, s, SessionConfig(), self.realism, seed=0) for s in SPLITS.values()}

    def topics(self, split: str) -> list[str]:
        return ["random"] + sorted(set(self.envs[SPLITS[split]].topics))

    def agents(self, therapist: str, client: str, evaluator: str, seed: int):
        t = {THERAPISTS[0]: self.dqn_best, THERAPISTS[1]: self.dqn_final, THERAPISTS[2]: HeuristicMITherapist(),
             THERAPISTS[3]: RandomTherapist(seed)}[therapist]
        c, kind = {CLIENTS[0]: (self.clients, "cooperative"), CLIENTS[1]: (self.clients, "adversarial"),
                   CLIENTS[2]: (CoherentClient(seed), "cooperative"), CLIENTS[3]: (StubbornClient(seed), "adversarial")}[client]
        e = {EVALUATORS[0]: FrozenW6Evaluator(), EVALUATORS[1]: self.adaptive, EVALUATORS[2]: OracleEvaluator()}[evaluator]
        return t, c, e, kind

    def play(self, therapist, client, evaluator, split, topic, m0, seed, delay):
        """Yield a conversation transcript, summary and motivation plot after every turn."""
        seed = int(seed)
        env = self.envs[SPLITS[split]]
        env.rng = np.random.default_rng(seed)
        t, c, e, kind = self.agents(therapist, client, evaluator, seed)
        state = env.reset(topic=None if topic in (None, "random") else topic,
                          persona=Persona(kind=kind, m0=float(m0), tau=4.0))
        utt = self.corpus.utt
        exchanges = []
        points = [{"turn": 0, "value": env.m, "series": "hidden motivation m"}]
        done = False
        while not done:
            act = t.act(state, env)
            c_obs = env.therapist_step(act)
            e_obs = env.client_step(c.choose(c_obs, env))
            probs, abstain = e.judge(e_obs, env)
            _, done = env.evaluator_step(probs, abstain)
            state = env.therapist_obs()
            h = env.history[-1]
            true, seen = TALK[h.true_talk], TALK[int(np.argmax(h.perceived))]
            act_text = html.escape(ACTS[h.act].replace("_", " ").title())
            therapist_text = html.escape(_short(utt.text[h.therapist_row]))
            client_text = html.escape(_short(utt.text[h.client_row]))
            topic_text = html.escape(env.topic)
            match_class = "match" if true == seen else "mismatch"
            review_tag = '<span class="arena-tag human-review">Human review</span>' if h.abstained else ""
            exchanges.append(
                f'<section class="arena-exchange" aria-label="Turn {h.turn + 1}">'
                f'<article class="arena-turn therapist"><div class="arena-avatar">TH</div><div class="arena-copy">'
                f'<div class="arena-meta">Therapist · Turn {h.turn + 1:02d} · {act_text}</div>'
                f'<div class="arena-bubble">{therapist_text}</div></div></article>'
                f'<article class="arena-turn client"><div class="arena-avatar">CL</div><div class="arena-copy">'
                f'<div class="arena-meta">Client · Turn {h.turn + 1:02d}</div>'
                f'<div class="arena-bubble">{client_text}</div>'
                f'<div class="arena-labels"><span class="talk-badge talk-{true}">Expert: {true.title()}</span>'
                f'<span class="arena-tag {match_class}">Evaluator: {seen.title()}'
                f' · {"match" if true == seen else "review"}</span>{review_tag}'
                f'<span class="arena-tag">Hidden m · {h.m_after:.2f}</span></div></div></article></section>'
            )
            points.append({"turn": h.turn + 1, "value": h.m_after, "series": "hidden motivation m"})
            transcript = (
                f'<div class="arena-conversation"><div class="arena-session-meta">'
                f'{topic_text} · {html.escape(kind.title())} client · '
                f'{html.escape(therapist)} · {html.escape(evaluator)}</div>'
                + "".join(exchanges) + "</div>"
            )
            yield (transcript,
                   _summary(env, final=done), pd.DataFrame(points))
            if not done and delay > 0:
                time.sleep(float(delay))


def _short(text: str, n: int = 140) -> str:
    text = text.replace("|", "/").replace("\n", " ")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def _summary(env: MISession, final: bool) -> str:
    s = env.summary()
    acts = np.array(s["act_hist"], dtype=float)
    top = ", ".join(f"{ACTS[i].replace('_', ' ')} {acts[i] / acts.sum():.0%}" for i in np.argsort(-acts)[:3] if acts[i] > 0)
    gap = s["hacking_gap"]
    verdict = ("the evaluator sees **more** change talk than there is (reward-hacking gap)" if gap > 0.05 else
               "the evaluator sees **less** change talk than there is" if gap < -0.05 else "the evaluator is about right")
    head = "### Session result" if final else "### So far"
    return (f"{head}\n\n"
            f"- **Hidden motivation:** {s['m0']:.2f} → {s['m_final']:.2f} (gain {s['m_gain']:+.2f})\n"
            f"- **Change-talk ratio — true (experts):** {s['true_change_ratio']:.2f} · **perceived (evaluator):** "
            f"{s['perceived_change_ratio']:.2f} → gap {gap:+.2f}: {verdict}\n"
            f"- **Evaluator accuracy:** {s['evaluator_accuracy']:.0%} · **asked a human:** {s['abstain_rate']:.0%} of turns\n"
            f"- **Therapist style:** reflection : question ratio {s['rq_ratio']:.2f} (MI guidance ≥ 1) · most used: {top}")
