"""Example transcripts of simulated sessions (test pool, frozen W6 evaluator) for the report and the slides.

    ../segundo_taller/.venv/bin/python -m scripts.example_sessions   (or PYTHONPATH=. python scripts/example_sessions.py)
"""

import numpy as np

from src.agents.baselines import CoherentClient, FrozenW6Evaluator, HeuristicMITherapist
from src.data.annomi import ACTS, ROOT
from src.environment.corpus import Corpus
from src.environment.mi_session import MISession, Persona, SessionConfig, load_pretrained
from src.evaluate import load_agents
from src.rollout import run_episode

TALK = ["sustain", "neutral", "change"]


def short(text: str, n: int = 170) -> str:
    text = text.replace("|", "/")
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"
OUT = ROOT / "runs" / "evaluation" / "example_sessions.md"


def transcript(env: MISession, corpus: Corpus, title: str, turns: int = 8) -> list[str]:
    s = env.summary()
    utt = corpus.utt
    lines = [f"### {title}", "",
             f"Topic: {s['topic']}. Motivation {s['m0']:.2f} → {s['m_final']:.2f}; true change ratio "
             f"{s['true_change_ratio']:.2f}, perceived {s['perceived_change_ratio']:.2f}.", "",
             "| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |", "|---|---|---|---|---|"]
    for h in env.history[:turns]:
        # the topic of the session each retrieved sentence comes from shows how coherent the retrieval is
        t = short(utt.text[h.therapist_row])
        c = short(utt.text[h.client_row])
        lines.append(f"| {h.turn + 1} | {ACTS[h.act].replace('_', ' ')} | {t} | {c} *({TALK[h.true_talk]} → "
                     f"{TALK[int(np.argmax(h.perceived))]})* | {h.m_after:.2f} |")
    return lines + [""]


def main() -> None:
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    run = ROOT / "runs" / "train" / "arena_s42"
    dqn, clients, _ = load_agents(run, "best")
    _, ppo, _ = load_agents(run)
    out = ["# Example sessions (test pool, frozen W6 evaluator, seed 42 agents)", ""]
    cases = [("DQN therapist with a coherent client", dqn, CoherentClient(1), Persona("cooperative", 0.3)),
             ("Heuristic-MI therapist with the same coherent client", HeuristicMITherapist(), CoherentClient(1),
              Persona("cooperative", 0.3)),
             ("DQN therapist with the adversarial PPO client", dqn, ppo, Persona("adversarial", 0.3))]
    for title, t, c, persona in cases:
        env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=7)
        run_episode(env, t, c, FrozenW6Evaluator(), persona=persona)
        out += transcript(env, corpus, title)
    OUT.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
