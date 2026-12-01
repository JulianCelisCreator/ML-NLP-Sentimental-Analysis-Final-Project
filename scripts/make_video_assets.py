"""Animated GIFs for the video (no ffmpeg needed): a simulated session played turn by turn, and the training curves
drawing themselves phase by phase. Output: report/video/*.gif.

    PYTHONPATH=. ../segundo_taller/.venv/bin/python scripts/make_video_assets.py
"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from src.agents.baselines import CoherentClient, FrozenW6Evaluator
from src.data.annomi import ACTS, ROOT
from src.environment.corpus import Corpus
from src.environment.mi_session import MISession, Persona, SessionConfig, load_pretrained
from src.evaluate import load_agents
from src.rollout import run_episode

OUT = ROOT / "report" / "video"
TALK = ["sustain", "neutral", "change"]
TALK_COLOR = {"sustain": "#C4561A", "neutral": "#7F7F7F", "change": "#3F7D52"}
INK, PAPER, BLUE = "#14213D", "#F7F5F0", "#2B6CB0"


def short(text: str, n: int = 150) -> str:
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


def session_gif(corpus, dyn, realism) -> None:
    therapist, _, _ = load_agents(ROOT / "runs" / "train" / "arena_s42", "best")
    env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=11)
    run_episode(env, therapist, CoherentClient(1), FrozenW6Evaluator(), persona=Persona("cooperative", 0.25))
    hist, utt = env.history[:10], corpus.utt
    fig = plt.figure(figsize=(12, 6.75), facecolor=PAPER)
    ax_t = fig.add_axes([0.03, 0.05, 0.64, 0.86])
    ax_m = fig.add_axes([0.74, 0.12, 0.22, 0.74])
    fig.text(0.03, 0.94, f"A simulated session (test topic: {env.topic}) · DQN therapist vs a coherent client",
             fontsize=13, weight="bold", color=INK)

    def draw(k):
        ax_t.clear()
        ax_t.axis("off")
        ax_t.set_xlim(0, 1)
        ax_t.set_ylim(0, 1)
        y = 0.98
        for h in hist[max(0, k - 2):k + 1]:             # the last three turns
            t = textwrap.fill(short(utt.text[h.therapist_row]), 78)
            c = textwrap.fill(short(utt.text[h.client_row]), 78)
            true, seen = TALK[h.true_talk], TALK[int(np.argmax(h.perceived))]
            ax_t.text(0, y, f"Turn {h.turn + 1} · therapist act: {ACTS[h.act].replace('_', ' ')}", fontsize=10,
                      weight="bold", color=BLUE, va="top")
            y -= 0.045
            ax_t.text(0.02, y, t, fontsize=9.5, color=INK, va="top")
            y -= 0.045 * (t.count("\n") + 1) + 0.02
            ax_t.text(0.02, y, c, fontsize=9.5, color="#333333", va="top", style="italic")
            y -= 0.045 * (c.count("\n") + 1) + 0.005
            ax_t.text(0.02, y, f"expert label: {true}   ·   evaluator sees: {seen}", fontsize=9,
                      color=TALK_COLOR[true], va="top", weight="bold")
            y -= 0.07
        ax_m.clear()
        ms = [env.persona.m0] + [h.m_after for h in hist[:k + 1]]
        ax_m.plot(range(len(ms)), ms, color=BLUE, marker="o", lw=2)
        ax_m.set(xlim=(0, len(hist)), ylim=(0, 1.02), xlabel="turn", title="hidden motivation m")
        ax_m.set_facecolor("#FFFDF8")
        for t_, h in enumerate(hist[:k + 1]):
            ax_m.scatter(t_ + 1, 0.03, color=TALK_COLOR[TALK[h.true_talk]], s=40)

    anim = FuncAnimation(fig, draw, frames=len(hist), interval=2600)
    anim.save(OUT / "session_playback.gif", writer=PillowWriter(fps=0.4), dpi=90, savefig_kwargs={"facecolor": PAPER})
    plt.close(fig)


def training_gif() -> None:
    ev = pd.concat([pd.read_csv(ROOT / "runs" / "train" / f"arena_s{s}" / "eval.csv") for s in (42, 43, 44)])
    g = ev.groupby(["client", "episode"])[["m_gain", "hacking_gap"]].mean().reset_index()
    eps = sorted(g.episode.unique())
    colors = {"coherent": "#2B6CB0", "stubborn": "#C4561A", "ppo_coop": "#5A9E6F", "ppo_adv": "#8E5BB5"}
    phases = [(0, 4000, "phase 2", "#EFE8DA"), (4000, 7000, "phase 3", "#DCE6F2"),
              (7000, 8500, "phase 4", "#F6E0D0"), (8500, 10500, "phase 5", "#DDEBDD")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), facecolor=PAPER)

    def draw(k):
        for ax, (m, title) in zip(axes, [("m_gain", "true motivation gain (validation)"),
                                         ("hacking_gap", "reward-hacking gap: perceived − true")]):
            ax.clear()
            for a, b, name, col in phases:
                ax.axvspan(a, b, color=col, lw=0)
                if eps[k] >= a:
                    ax.text((a + b) / 2, 0.97, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=8, color=INK)
            for cl, d in g.groupby("client"):
                d = d[d.episode <= eps[k]]
                ax.plot(d.episode, d[m], color=colors[cl], lw=2, marker="o", ms=3, label=cl)
            ax.set(xlim=(0, 10600), ylim=(-0.2, 0.75) if m == "m_gain" else (-0.2, 0.6), title=title,
                   xlabel="training episode")
        axes[0].legend(fontsize=8, loc="lower right")
        fig.suptitle(f"MI-Arena training, mean of 3 seeds · episode {eps[k]:,}", color=INK, weight="bold")

    anim = FuncAnimation(fig, draw, frames=len(eps), interval=600)
    anim.save(OUT / "training_curves.gif", writer=PillowWriter(fps=2), dpi=80, savefig_kwargs={"facecolor": PAPER})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    training_gif()
    session_gif(corpus, dyn, realism)
    print(sorted(p.name for p in OUT.glob("*.gif")))
