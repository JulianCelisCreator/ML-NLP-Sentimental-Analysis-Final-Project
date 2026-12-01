"""Figures for the final report: the architecture diagram, plus copies of the evaluation figures into report/figures/.

    .venv/bin/python scripts/make_report_figures.py
"""

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
INK, BLUE, ORANGE, GREEN, GREY, PAPER = "#14213D", "#2B6CB0", "#C4561A", "#3F7D52", "#7F7F7F", "#F7F5F0"


def box(ax, x, y, w, h, title, lines, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc="#FFFDF8", ec=color, lw=2))
    ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=12, weight="bold", color=color)
    ax.text(x + w / 2, y + h - 0.16, "\n".join(lines), ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.35)


def arrow(ax, a, b, text="", color=INK, rad=0.0, off=(0, 0.03)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.6,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + off[0], (a[1] + b[1]) / 2 + off[1], text, ha="center", fontsize=8, color=color)


def architecture():
    fig, ax = plt.subplots(figsize=(12, 5.4))
    ax.set_xlim(0, 3.1)
    ax.set_ylim(0, 1.4)
    ax.axis("off")
    fig.patch.set_facecolor(PAPER)
    box(ax, 0.05, 0.92, 0.85, 0.45, "Therapist (DQN)", ["observes the PERCEIVED state", "W4 latent (16-d) + 25 summary entries",
        "acts: 8 MI acts", "reward: perceived change − sustain", "+ MITI fidelity − unsolicited advice"], BLUE)
    box(ax, 1.12, 0.92, 0.85, 0.45, "Client (2 × PPO)", ["cooperative / adversarial persona", "observes WORLD state + act + own m",
        "acts: 1 of ≤24 real AnnoMI replies", "reward: coherence or resist + fool", "+ W5 realism (log D)"], ORANGE)
    box(ax, 2.19, 0.92, 0.85, 0.45, "Evaluator (bandit)", ["W6 RoBERTa features of the reply", "adaptive head (audits + rehearsal)",
        "acts: probabilities; trust / abstain", "reward: +1 correct, −1 wrong,", "−0.3 abstain (human codes it)"], GREEN)
    box(ax, 0.05, 0.03, 2.99, 0.45, "Environment (AnnoMI corpus, 133 real sessions)", [
        "retrieval: act → real therapist sentence; talk type → real client candidates (same split, same topic)",
        "hidden motivation m ← m + η·adv(act), adv from the W2 dynamics model fitted on 3,316 real exchanges",
        "world state (fixed W6 reference) drives the client  ·  perceived state (evaluator outputs) feeds the therapist",
        "ground truth: expert label of every sentence  →  reward-hacking gap = perceived − true change ratio"], INK)
    arrow(ax, (0.9, 1.08), (1.12, 1.08), "act → sentence")
    arrow(ax, (1.97, 1.08), (2.19, 1.08), "reply")
    arrow(ax, (2.6, 0.92), (0.5, 0.92), "perceived probabilities → perceived state (what the therapist sees)", color=GREEN, rad=-0.15, off=(0.15, -0.185))
    arrow(ax, (1.25, 0.48), (1.25, 0.92), "world state, m", color=ORANGE, off=(-0.13, -0.06))
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=150, facecolor=PAPER)
    plt.close(fig)


def copy_evaluation():
    src = ROOT / "runs" / "evaluation"
    for p in src.glob("*.png"):
        shutil.copy(p, FIG / p.name)
    for p in (ROOT / "runs" / "pretrain").glob("*.png"):
        shutil.copy(p, FIG / p.name)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    copy_evaluation()
    print(sorted(p.name for p in FIG.glob("*.png")))
