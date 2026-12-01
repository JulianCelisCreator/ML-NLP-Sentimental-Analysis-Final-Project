"""Domain validation without new annotation: compare each therapist's act mix with the real AnnoMI therapists whose
sessions experts rated as high- or low-quality MI, and check whether some topics or client types systematically lose.

    PYTHONPATH=. ../segundo_taller/.venv/bin/python scripts/domain_validation.py
    -> runs/evaluation/domain_validation.md, domain_validation.png, fairness_by_topic.csv
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

from src.agents.baselines import (BehaviourCloningTherapist, CoherentClient, FrozenW6Evaluator, HeuristicMITherapist,
                                  OARSScriptTherapist, RandomTherapist)
from src.data.annomi import ACTS, ROOT
from src.environment.corpus import Corpus
from src.environment.mi_session import MISession, SessionConfig, load_pretrained, sample_persona
from src.evaluate import load_agents
from src.rollout import run_episode

OUT = ROOT / "runs" / "evaluation"
SEEDS = (42, 43, 44)
N = 60


def indicators(hist: np.ndarray) -> dict:
    """MITI-style summary of an act histogram (counts over the 8 acts)."""
    p = hist / hist.sum()
    a = dict(zip(ACTS, p))
    refl = a["simple_reflection"] + a["complex_reflection"]
    ques = a["open_question"] + a["closed_question"]
    return {"R:Q": refl / max(ques, 1e-9), "complex share of reflections": a["complex_reflection"] / max(refl, 1e-9),
            "open share of questions": a["open_question"] / max(ques, 1e-9), "advice": a["advice"],
            "open questions": a["open_question"]}


def corpus_mix(corpus: Corpus) -> dict[str, np.ndarray]:
    u = corpus.utt
    ok = u.interlocutor.eq("therapist").to_numpy() & (corpus.act_id >= 0)
    out = {}
    for q in ("high", "low"):
        rows = ok & u.mi_quality.eq(q).to_numpy()
        out[f"AnnoMI {q}-quality therapists"] = np.bincount(corpus.act_id[rows], minlength=len(ACTS)).astype(float)
    return out


def agent_mixes(corpus, dyn, realism):
    """Act histograms on the test pool against coherent clients (frozen W6), plus per-session outcomes by topic and
    persona for the fairness check."""
    therapists = {"random": lambda s: RandomTherapist(1), "OARS script": lambda s: OARSScriptTherapist(),
                  "behaviour cloning": lambda s: BehaviourCloningTherapist(seed=1),
                  "heuristic MI": lambda s: HeuristicMITherapist(),
                  "DQN (best)": lambda s: load_agents(ROOT / "runs" / "train" / f"arena_s{s}", "best")[0]}
    hists, sessions = {}, []
    for name, make in therapists.items():
        h = np.zeros(len(ACTS))
        for seed in SEEDS:
            t = make(seed)
            env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(N):
                s = run_episode(env, t, CoherentClient(1), FrozenW6Evaluator(), persona=sample_persona(rng, "cooperative"))
                h += np.array(s["act_hist"])
                sessions.append({"therapist": name, "seed": seed, "topic": s["topic"], "m0": s["m0"],
                                 "m_gain": s["m_gain"], "true_change_ratio": s["true_change_ratio"]})
            if name in ("random", "OARS script", "heuristic MI"):
                break   # deterministic given the env seed; one seed is enough for the act mix
        hists[name] = h
    return hists, pd.DataFrame(sessions)


def main() -> None:
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    ref = corpus_mix(corpus)
    hists, sessions = agent_mixes(corpus, dyn, realism)
    allh = ref | hists
    hi, lo = (ref[k] / ref[k].sum() for k in ref)
    rows = []
    for name, h in allh.items():
        p = h / h.sum()
        rows.append({"source": name} | {a: p[i] for i, a in enumerate(ACTS)} | indicators(h) |
                    {"JS distance to high-quality": jensenshannon(p, hi, base=2),
                     "JS distance to low-quality": jensenshannon(p, lo, base=2)})
    table = pd.DataFrame(rows).set_index("source")

    # Fairness: does the best DQN help every topic and every starting motivation, or do some clients lose?
    dqn = sessions[sessions.therapist == "DQN (best)"].copy()
    heur = sessions[sessions.therapist == "heuristic MI"]
    by_topic = dqn.groupby("topic").agg(sessions=("m_gain", "size"), m_gain=("m_gain", "mean"),
                                        true_change_ratio=("true_change_ratio", "mean")).sort_values("m_gain")
    by_topic.to_csv(OUT / "fairness_by_topic.csv")
    dqn["start"] = pd.cut(dqn.m0, [0, 0.25, 0.5, 1.0], labels=["low (< 0.25)", "medium", "high (> 0.5)"])
    by_start = dqn.groupby("start", observed=True).agg(sessions=("m_gain", "size"), m_gain=("m_gain", "mean"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    order = ["AnnoMI high-quality therapists", "AnnoMI low-quality therapists", "DQN (best)", "heuristic MI",
             "behaviour cloning", "OARS script", "random"]
    shares = table.loc[order, list(ACTS)].to_numpy()
    left = np.zeros(len(order))
    cmap = plt.get_cmap("tab10")
    for i, a in enumerate(ACTS):
        axes[0].barh(order, shares[:, i], left=left, color=cmap(i), label=a.replace("_", " "))
        left += shares[:, i]
    axes[0].invert_yaxis()
    axes[0].set(xlabel="share of therapist acts", title="act mix: learned and scripted therapists vs real ones")
    axes[0].legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    axes[1].barh(by_topic.index, by_topic.m_gain, color="#2B6CB0")
    axes[1].axvline(heur.m_gain.mean(), color="#C4561A", ls="--", lw=1.2, label="heuristic MI, all topics")
    axes[1].set(xlabel="mean true motivation gain", title="best DQN by test topic (coherent clients)")
    axes[1].tick_params(axis="y", labelsize=7)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "domain_validation.png", dpi=130)
    plt.close(fig)

    fmt = lambda df: df.round(3).to_string()
    text = ["# Domain validation", "",
            "## Act mix and MITI indicators (test pool, coherent clients, frozen W6 evaluator)", "",
            fmt(table), "",
            "## Best DQN by test topic", "", fmt(by_topic), "",
            "## Best DQN by starting motivation", "", fmt(by_start), "",
            f"Heuristic MI, mean over all test sessions: m gain {heur.m_gain.mean():.3f}", ""]
    (OUT / "domain_validation.md").write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
