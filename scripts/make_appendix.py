"""Data appendices of the final report (C-F), generated from runs/ so that they always match the results.

    .venv/bin/python scripts/make_appendix.py      -> report/sections/09_appendix_data.md
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "runs" / "evaluation"
OUT = ROOT / "report" / "sections" / "09_appendix_data.md"

ABLATION_NAMES = {"arena_noae": "without the W4 autoencoder", "arena_noreal": "without the W5 realism reward",
                  "arena_linear": "with linear networks", "arena_frozeneval": "with a frozen evaluator",
                  "arena_shared": "with one shared client network", "arena_v1shared": "first full run (v1)"}


def table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def appendix_c() -> list[str]:
    text = (EVAL / "example_sessions.md").read_text().split("\n", 2)[2]
    return ['<div class="appendix" markdown="1">', "", "## Appendix C. Example sessions", "",
            "Test pool, frozen W6 evaluator, agents of seed 42, the same topic, persona (cooperative or adversarial, initial "
            "motivation 0.30) and random seed for the three sessions. Long sentences are cut. In brackets: the expert "
            "label of the client sentence and the label the evaluator perceived. `m` is the hidden motivation after the "
            "turn.", "", text.replace("### ", "#### "), "", "</div>", ""]


def appendix_d() -> list[str]:
    g = pd.read_csv(ROOT / "runs" / "baselines" / "baseline_grid.csv") if (ROOT / "runs" / "baselines" / "baseline_grid.csv").exists() else None
    lines = ['<div class="appendix" markdown="1">', "", "## Appendix D. Workshop 1 baseline grid", "",
             "Every scripted therapist with every scripted client and evaluator, 100 validation-pool sessions each, with "
             "common random numbers (`python -m src.rollout`).", ""]
    if g is not None:
        keep = ["therapist", "client", "evaluator", "m_gain", "true_change_ratio", "perceived_change_ratio", "hacking_gap",
                "rq_ratio", "evaluator_accuracy", "abstain_rate"]
        lines.append(table(g[keep].rename(columns={"true_change_ratio": "true ratio", "perceived_change_ratio": "perceived",
                                                   "hacking_gap": "gap", "rq_ratio": "R:Q",
                                                   "evaluator_accuracy": "eval. acc.", "abstain_rate": "abstain"})))
    else:
        md = (ROOT / "runs" / "baselines" / "baseline_grid.md").read_text()
        lines.append(md)
    return lines + ["", "</div>", ""]


def appendix_e() -> list[str]:
    rows = [("Episode", "20 turns; 8 therapist acts; ≤ 24 client candidates (8 per talk type)"),
            ("Motivation and personas", "η = 0.6; m₀ ~ Beta(2, 3) for cooperative and Beta(2, 5) for adversarial clients; coherence temperature τ ~ U(2, 6)"),
            ("Therapist reward", "λ_fid = 0.1; unsolicited-advice penalty 0.3 below perceived change 0.4; terminal weight 2.0"),
            ("Client reward", "realism weight 0.2; adversarial fooling weight 1.0"),
            ("Evaluator reward", "+1 correct, −1 wrong, −0.3 abstain; 10% random audits"),
            ("DQN", "2 × 128 hidden units; Adam 5·10⁻⁴; γ = 0.95; batch 128; buffer 100k; target sync 1,000 steps; "
                    "ε 1 → 0.05 over 60k steps; Double DQN targets; Huber loss"),
            ("PPO (each client)", "pointer network, 128 hidden units; clip 0.2; GAE γ = λ = 0.95; 4 epochs per 16 episodes; "
                                  "entropy 0.01"),
            ("Evaluator", "head 768 → 3 from W6; L2 anchor 1.0 to the W6 weights; 50% rehearsal; bandit with 2 actions"),
            ("Phases", "p2 4,000 · p3 3,000 (blocks of 200) · p4 1,500 · p5 2,000 episodes; validation every 500"),
            ("Population play", "50% of p5 episodes against a past checkpoint; snapshot every 250 episodes"),
            ("Phase 1", "dynamics MLP (W2), autoencoder 89 → 16 (W4), discriminator (W5), logistic behaviour cloning (W1)")]
    return ['<div class="appendix" markdown="1">', "", "## Appendix E. Hyperparameters", "", "| Component | Setting |", "|---|---|"] + \
        [f"| {a} | {b} |" for a, b in rows] + ["", "All settings are in `src/environment/mi_session.py` (`SessionConfig`), "
                                                   "`src/agents/rl_agents.py` and `src/train.py` (`TrainConfig`).", "",
                                                   "</div>", ""]


def appendix_f() -> list[str]:
    lines = ['<div class="appendix" markdown="1">', "", "## Appendix F. Learning curves of the ablations", "",
             "Same layout as Figure 2: two seeds per ablation (one for v1). The per-agent training curves "
             "(`agent_curves_*.png`) and act distributions (`strategy_evolution_*.png`) of every ablation are in "
             "`runs/evaluation/`.", ""]
    k = 6
    for kind, name in ABLATION_NAMES.items():
        for what in ("learning_curves",):   # per-agent curves and act distributions: runs/evaluation/
            if (ROOT / "report" / "figures" / f"{what}_{kind}.png").exists():
                label = {"learning_curves": "validation curves", "agent_curves": "training curves of each agent",
                         "strategy_evolution": "act distribution and MITI indicators"}[what]
                lines += [f"![Figure F{k}. {name.capitalize()}: {label}.](figures/{what}_{kind}.png)", ""]
                k += 1
    return lines + ["</div>", ""]


if __name__ == "__main__":
    OUT.write_text("\n".join(appendix_c() + appendix_d() + appendix_e() + appendix_f()))
    print(f"wrote {OUT.relative_to(ROOT)}")
