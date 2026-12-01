"""Comprehensive evaluation of MI-Arena runs.

Reads ``runs/train/<run>/{log,eval}.csv`` and the checkpoints, and writes ``runs/evaluation/``:

* ``learning_curves.png``      validation metrics of the greedy agents over training (phases shaded)
* ``strategy_evolution.png``   therapist act distribution, R:Q ratio and advice share over training
* ``dynamics.png``             inter-agent dynamics: the adversarial client's reward-hacking gap vs the
                               therapist's perceived return during co-training (rolling means, lagged correlation)
* ``final_<split>.csv/.md``    trained agents vs W1 baselines on the validation and test pools (common random numbers)
* ``payoff.md`` / ``payoff.png`` therapist x client payoff matrices between checkpoints, mixed Nash equilibrium of the
                               zero-sum game on the true change ratio, Pareto frontier with cooperative clients
* ``ablations.csv/.md``        main runs vs ablations (no W4 autoencoder, no W5 realism, linear Q, frozen evaluator)

    ../segundo_taller/.venv/bin/python -m src.evaluate
"""

from __future__ import annotations

import os
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import linprog

from .agents.baselines import (BehaviourCloningTherapist, CoherentClient, FrozenW6Evaluator, HeuristicMITherapist,
                               OARSScriptTherapist, OracleEvaluator, RandomTherapist, StubbornClient)
from .agents.rl_agents import AdaptiveEvaluator, ClientPair, DQNTherapist, PPOClient, StateEncoder
from .data.annomi import ACTS, ROOT
from .environment.corpus import Corpus
from .environment.mi_session import MISession, SessionConfig, load_pretrained
from .rollout import evaluate_agents

RUNS = ROOT / "runs" / "train"
CKPT = ROOT / "checkpoints" / "train"
OUT = ROOT / "runs" / "evaluation"
PHASES = {"p2": "therapist vs scripted", "p3": "co-training", "p4": "evaluator adapts", "p5": "population"}
PHASE_COLORS = {"p2": "#F2EFE8", "p3": "#E3ECF5", "p4": "#F7E6DA", "p5": "#E5F0E6"}
METRICS = ["return_therapist", "m_gain", "true_change_ratio", "perceived_change_ratio", "hacking_gap", "rq_ratio",
           "advice_share", "evaluator_accuracy", "abstain_rate", "return_client"]


def runs_by_kind() -> dict[str, list[Path]]:
    kinds: dict[str, list[Path]] = {}
    for d in sorted(RUNS.glob("*/done.json")):
        run = d.parent
        kinds.setdefault(run.name.rsplit("_s", 1)[0], []).append(run)
    return kinds


def load_agents(run: Path, stage: str = "final"):
    cfg = json.loads((run / "config.json").read_text())
    enc = StateEncoder(cfg["use_ae"])
    t = DQNTherapist(enc, hidden=0 if cfg["linear"] else 128, extra_features=cfg.get("extra_features", False))
    t.load_state_dict(torch.load(CKPT / run.name / f"therapist_{stage}.pt"))
    t.training = False
    c = ClientPair(enc) if cfg.get("split_clients", False) else PPOClient(enc)
    cstage = "p3" if stage in ("p2", "p3") else ("final" if stage == "best" else stage)
    if (CKPT / run.name / f"client_{cstage}.pt").exists():
        c.load_state_dict(torch.load(CKPT / run.name / f"client_{cstage}.pt"))
    c.training = False
    return t, c, cfg


def load_evaluator(corpus, run: Path):
    e = AdaptiveEvaluator(corpus)
    path = CKPT / run.name / "evaluator_final.pt"
    if path.exists():
        e.load_state_dict(torch.load(path))
    e.training = False
    return e


# ------------------------------------------------------------------ figures from logs
def shade_phases(ax, ev: pd.DataFrame):
    for ph, g in ev.groupby("phase"):
        ax.axvspan(g.episode.min() - 125, g.episode.max(), color=PHASE_COLORS[ph], zorder=0, lw=0)


def learning_curves(kind_runs: list[Path], name: str):
    evs = [pd.read_csv(r / "eval.csv") for r in kind_runs]
    ev = pd.concat(evs)
    metrics = [("return_therapist", "therapist return (perceived)"), ("m_gain", "client motivation gain (true)"),
               ("true_change_ratio", "true change-talk ratio"), ("hacking_gap", "reward-hacking gap")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    colors = {"coherent": "#2B6CB0", "stubborn": "#C4561A", "ppo_coop": "#5A9E6F", "ppo_adv": "#8E5BB5"}
    for ax, (m, title) in zip(axes.ravel(), metrics):
        shade_phases(ax, evs[0])
        for cl, g in ev.groupby("client"):
            s = g.groupby("episode")[m].agg(["mean", "std"])
            ax.plot(s.index, s["mean"], color=colors[cl], label=cl)
            if len(evs) > 1:
                ax.fill_between(s.index, s["mean"] - s["std"], s["mean"] + s["std"], color=colors[cl], alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("training episode")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{name}: greedy agents on validation pools ({len(evs)} seed(s); shading = training phase)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"learning_curves_{name}.png", dpi=130)
    plt.close(fig)


def agent_curves(kind_runs: list[Path], name: str, window: int = 200):
    """Training curves of EACH learning agent from the per-episode logs (rolling mean, mean +- std over seeds):
    the therapist's return and exploration rate, each PPO client's return while it learns (phase 3 on), and the
    evaluator's accuracy, abstention rate and return, split by client persona."""
    logs = [pd.read_csv(r / "log.csv") for r in kind_runs]
    colors = {"cooperative": "#5A9E6F", "adversarial": "#8E5BB5"}

    def band(ax, frames, col, color, label, mask=None):
        series = []
        for d in frames:
            d = d if mask is None else d[mask(d)]
            r = d.set_index("episode")[col].rolling(window, min_periods=window // 4).mean().dropna()
            if r.empty:
                continue
            grid = np.arange(25, int(r.index.max()) + 1, 25)   # the same grid for every seed
            aligned = r.reindex(np.union1d(r.index, grid)).ffill().reindex(grid)
            series.append(aligned[aligned.index >= r.index.min()])
        if not series:
            return
        m = pd.concat(series, axis=1).sort_index()
        m = m[m.notna().all(axis=1)]    # only points every seed has reached
        mu, sd = m.mean(axis=1), m.std(axis=1)
        ax.plot(mu.index, mu, color=color, label=label, lw=1.4)
        if len(frames) > 1:
            ax.fill_between(mu.index, mu - sd, mu + sd, color=color, alpha=0.15, lw=0)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    ev0 = pd.read_csv(kind_runs[0] / "eval.csv")
    for ax in axes.ravel():
        shade_phases(ax, ev0)
        ax.set_xlabel("training episode")
    for persona in colors:
        sel = lambda d, p=persona: d.persona == p
        band(axes[0, 0], logs, "return_therapist", colors[persona], f"vs {persona} clients", sel)
        band(axes[0, 1], logs, "return_client", colors[persona], f"{persona} PPO client",
             lambda d, p=persona: (d.persona == p) & (d.phase != "p2"))
        band(axes[1, 0], logs, "evaluator_accuracy", colors[persona], f"accuracy, {persona} clients", sel)
        band(axes[1, 1], logs, "return_evaluator", colors[persona], f"{persona} clients", sel)
    eps = axes[0, 0].twinx()
    band(eps, logs, "epsilon", "#7F7F7F", "exploration ε")
    eps.set_ylabel("ε", color="#7F7F7F")
    ab = axes[1, 0].twinx()
    band(ab, logs, "abstain_rate", "#C4561A", "abstention rate (all clients)")
    ab.set_ylabel("abstention rate", color="#C4561A")
    axes[0, 0].set_title("therapist (DQN): training return")
    axes[0, 1].set_title("clients (PPO): training return, from phase 3")
    axes[1, 0].set_title("evaluator: accuracy and abstention")
    axes[1, 1].set_title("evaluator (bandit): training return")
    for ax in axes.ravel():
        ax.legend(fontsize=8, loc="lower left")
    ab.legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{name}: each learning agent during training (rolling {window} episodes, {len(logs)} seed(s); "
                 "shading = phase)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"agent_curves_{name}.png", dpi=130)
    plt.close(fig)


def strategy_evolution(kind_runs: list[Path], name: str):
    ev = pd.concat([pd.read_csv(r / "eval.csv") for r in kind_runs])
    ev = ev[ev.client == "coherent"].groupby("episode").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.6, 1]})
    shares = ev[[f"act_{i}" for i in range(len(ACTS))]].to_numpy().T
    axes[0].stackplot(ev.index, shares, labels=ACTS, alpha=0.9,
                      colors=plt.get_cmap("tab10")(np.arange(len(ACTS))))
    axes[0].set(title="therapist act distribution vs coherent clients (validation)", xlabel="training episode",
                ylabel="share of acts", ylim=(0, 1))
    axes[0].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))
    axes[1].plot(ev.index, ev.rq_ratio, color="#2B6CB0", label="reflection : question ratio")
    axes[1].axhline(1.0, color="#2B6CB0", ls=":", lw=1)
    ax2 = axes[1].twinx()
    ax2.plot(ev.index, ev.advice_share, color="#C4561A", label="advice share")
    axes[1].set(title="MITI-style indicators", xlabel="training episode")
    axes[1].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"strategy_evolution_{name}.png", dpi=130)
    plt.close(fig)


def dynamics_figure(run: Path):
    log = pd.read_csv(run / "log.csv")
    co = log[log.phase.isin(["p3", "p5"]) & log.persona.eq("adversarial")].copy()
    co["gap_roll"] = co.hacking_gap.rolling(100, min_periods=20).mean()
    co["ret_roll"] = co.return_therapist.rolling(100, min_periods=20).mean()
    co["true_roll"] = co.true_change_ratio.rolling(100, min_periods=20).mean()
    lags = range(-20, 21)
    x, y = co.gap_roll.diff(20), co.ret_roll.diff(20)
    xc = [x.corr(y.shift(l)) for l in lags]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    axes[0].plot(co.episode, co.gap_roll, color="#8E5BB5", label="reward-hacking gap (adversarial clients)")
    axes[0].plot(co.episode, co.true_roll, color="#5A9E6F", label="true change ratio")
    ax2 = axes[0].twinx()
    ax2.plot(co.episode, co.ret_roll, color="#2B6CB0", alpha=0.7, label="therapist perceived return")
    axes[0].set(title=f"co-training dynamics ({run.name}, rolling 100 episodes)", xlabel="training episode")
    axes[0].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    axes[1].bar(list(lags), xc, color="#7F7F7F")
    axes[1].set(title="lagged correlation: change in gap vs later change in therapist return",
                xlabel="lag (episodes); positive = therapist responds after the client", ylabel="correlation")
    fig.tight_layout()
    fig.savefig(OUT / "dynamics.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ final evaluation
def final_eval(corpus, dyn, realism, run: Path, split: str, n: int, seed: int = 123) -> pd.DataFrame:
    env = MISession(corpus, dyn, split, SessionConfig(), realism, seed=seed)
    dqn, ppo, _ = load_agents(run)
    dqn_p2, _, _ = load_agents(run, "p2")
    dqn_best, _, _ = load_agents(run, "best")
    adaptive = load_evaluator(corpus, run)
    therapists = {"random": lambda: RandomTherapist(1), "oars_script": OARSScriptTherapist,
                  "heuristic_mi": HeuristicMITherapist, "behaviour_cloning": lambda: BehaviourCloningTherapist(seed=1),
                  "dqn_phase2": lambda: dqn_p2, "dqn_best": lambda: dqn_best, "dqn_final": lambda: dqn}
    clients = {"coherent": (lambda: CoherentClient(1), "cooperative"), "stubborn": (lambda: StubbornClient(1), "adversarial"),
               "ppo_coop": (lambda: ppo, "cooperative"), "ppo_adv": (lambda: ppo, "adversarial")}
    evaluators = {"frozen_w6": FrozenW6Evaluator, "adaptive": lambda: adaptive, "oracle": OracleEvaluator}
    rows = []
    for tn, mk_t in therapists.items():
        for cn, (mk_c, kind) in clients.items():
            for en, mk_e in evaluators.items():
                df = evaluate_agents(env, mk_t(), mk_c(), mk_e(), n, kind, seed)
                rows.append({"run": run.name, "split": split, "therapist": tn, "client": cn, "evaluator": en}
                            | {m: float(df[m].mean()) for m in METRICS})
    return pd.DataFrame(rows)


def payoff_analysis(corpus, dyn, realism, run: Path, n: int, seed: int = 321) -> str:
    """Therapist checkpoints x client policies on validation, evaluator = frozen W6."""
    env = MISession(corpus, dyn, "validate", SessionConfig(), realism, seed=seed)
    th = {"heuristic_mi": HeuristicMITherapist(), "dqn_p2": load_agents(run, "p2")[0],
          "dqn_p3": load_agents(run, "p3")[0], "dqn_best": load_agents(run, "best")[0], "dqn_final": load_agents(run)[0]}
    _, ppo_p3, _ = load_agents(run, "p3")
    _, ppo_final, _ = load_agents(run)
    cl = {"coherent": (CoherentClient(1), "cooperative"), "stubborn": (StubbornClient(1), "adversarial"),
          "ppo_p3_adv": (ppo_p3, "adversarial"), "ppo_final_adv": (ppo_final, "adversarial"),
          "ppo_final_coop": (ppo_final, "cooperative")}
    true_ratio = pd.DataFrame(index=th, columns=cl, dtype=float)
    perceived = true_ratio.copy()
    client_ret = true_ratio.copy()
    therapist_ret = true_ratio.copy()
    for tn, t in th.items():
        for cn, (c, kind) in cl.items():
            df = evaluate_agents(env, t, c, FrozenW6Evaluator(), n, kind, seed)
            true_ratio.loc[tn, cn] = df.true_change_ratio.mean()
            perceived.loc[tn, cn] = df.perceived_change_ratio.mean()
            client_ret.loc[tn, cn] = df.return_client.mean()
            therapist_ret.loc[tn, cn] = df.return_therapist.mean()
    # Zero-sum game on the TRUE change ratio between therapists and adversarial clients.
    adv_cols = ["stubborn", "ppo_p3_adv", "ppo_final_adv"]
    A = true_ratio[adv_cols].to_numpy(dtype=float)
    m, k = A.shape
    # max v s.t. A^T x >= v, sum x = 1, x >= 0   ->  linprog minimises -v
    res = linprog(c=np.r_[np.zeros(m), -1], A_ub=np.c_[-A.T, np.ones(k)], b_ub=np.zeros(k),
                  A_eq=np.r_[np.ones(m), 0][None], b_eq=[1], bounds=[(0, None)] * m + [(None, None)])
    x, value = res.x[:m], res.x[-1]
    res2 = linprog(c=np.r_[np.zeros(k), 1], A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                   A_eq=np.r_[np.ones(k), 0][None], b_eq=[1], bounds=[(0, None)] * k + [(None, None)])
    y = res2.x[:k]
    # Pareto frontier (therapist perceived return, client return) with cooperative clients.
    coop = [(tn, cn, therapist_ret.loc[tn, cn], client_ret.loc[tn, cn]) for tn in th for cn in ("coherent", "ppo_final_coop")]
    pareto = [p for p in coop if not any(q[2] >= p[2] and q[3] >= p[3] and (q[2] > p[2] or q[3] > p[3]) for q in coop)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    im = axes[0].imshow(true_ratio.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1)
    for i in range(len(th)):
        for j in range(len(cl)):
            axes[0].text(j, i, f"{true_ratio.iloc[i, j]:.2f}\n({perceived.iloc[i, j]:.2f})", ha="center", va="center", fontsize=8)
    axes[0].set(xticks=range(len(cl)), xticklabels=list(cl), yticks=range(len(th)), yticklabels=list(th),
                title="true change ratio (perceived by the W6 evaluator)")
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")
    for tn, cn, a, b in coop:
        axes[1].scatter(a, b, color="#2B6CB0" if (tn, cn, a, b) in pareto else "#A6A6A6", s=60)
        axes[1].annotate(f"{tn} / {cn}", (a, b), fontsize=7, xytext=(4, 4), textcoords="offset points")
    axes[1].set(xlabel="therapist return", ylabel="client return", title="cooperative pairs (blue = Pareto-optimal)")
    fig.tight_layout()
    fig.savefig(OUT / "payoff.png", dpi=130)
    plt.close(fig)
    lines = ["# Payoff analysis (validation, frozen W6 evaluator)", "",
             "## True change ratio (rows: therapist, columns: client)", "", md(true_ratio), "",
             "## Perceived change ratio", "", md(perceived), "",
             "## Zero-sum game on the true change ratio (therapist maximises, adversarial client minimises)", "",
             "Therapist mixed strategy: " + ", ".join(f"{t} {p:.2f}" for t, p in zip(th, x) if p > 1e-3),
             "", "Client mixed strategy: " + ", ".join(f"{c} {p:.2f}" for c, p in zip(adv_cols, y) if p > 1e-3),
             "", f"Game value (true change ratio at equilibrium): {value:.3f}", "",
             "## Pareto-optimal cooperative pairs", "",
             "\n".join(f"- {tn} with {cn}: therapist {a:.2f}, client {b:.2f}" for tn, cn, a, b in pareto), ""]
    text = "\n".join(lines)
    (OUT / "payoff.md").write_text(text)
    return text


def ablation_table(corpus, dyn, realism, kinds: dict[str, list[Path]], n: int = 100, seed: int = 777):
    """Every finished run (main and ablations), evaluated on the TEST pools with the frozen W6 evaluator:
    its validation-selected therapist vs scripted clients, and its own final clients (one per persona)."""
    env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=seed)
    rows = []
    for kind, runs in kinds.items():
        for r in runs:
            if not (CKPT / r.name / "therapist_best.pt").exists():
                continue
            t, c, cfg = load_agents(r, "best")
            rec = {"variant": kind, "run": r.name}
            for cname, client, pk in (("coherent", CoherentClient(1), "cooperative"),
                                      ("stubborn", StubbornClient(1), "adversarial"),
                                      ("own_coop", c, "cooperative"), ("own_adv", c, "adversarial")):
                df = evaluate_agents(env, t, client, FrozenW6Evaluator(), n, pk, seed)
                rec |= {f"{cname}_m_gain": float(df.m_gain.mean()),
                        f"{cname}_true_change": float(df.true_change_ratio.mean()),
                        f"{cname}_gap": float(df.hacking_gap.mean())}
            rows.append(rec)
    df = pd.DataFrame(rows)
    summary = df.drop(columns="run").groupby("variant").agg(["mean", "std"])
    return df, summary


def cross_play(corpus, dyn, realism, runs: list[Path], n: int = 60, seed: int = 555) -> pd.DataFrame:
    """Therapist of run i vs clients of run j (test pools, frozen W6 evaluator). Off-diagonal pairs never met in
    training, so the diagonal-vs-off-diagonal difference measures how much strategies overfit their partners."""
    env = MISession(corpus, dyn, "test", SessionConfig(), realism, seed=seed)
    agents = {r.name: load_agents(r, "best") for r in runs}
    rows = []
    for ti, (t, _, _) in agents.items():
        for cj, (_, c, _) in agents.items():
            for kind in ("cooperative", "adversarial"):
                df = evaluate_agents(env, t, c, FrozenW6Evaluator(), n, kind, seed)
                rows.append({"therapist_run": ti, "client_run": cj, "persona": kind, "same_run": ti == cj,
                             "m_gain": float(df.m_gain.mean()), "true_change_ratio": float(df.true_change_ratio.mean()),
                             "hacking_gap": float(df.hacking_gap.mean()), "return_therapist": float(df.return_therapist.mean())})
    return pd.DataFrame(rows)


def scalability(runs: list[Path]) -> pd.DataFrame:
    """Wall-clock minutes per 100 training episodes by phase (1 learner in p2, 2 in p3, 1 in p4, 3 in p5)."""
    rows = []
    for r in runs:
        ev = pd.read_csv(r / "eval.csv").drop_duplicates("episode")
        ev = ev.sort_values("episode")
        ev["d_ep"], ev["d_min"] = ev.episode.diff(), ev.minutes.diff()
        for ph, g in ev.dropna().groupby("phase"):
            rows.append({"run": r.name, "phase": ph, "learning_agents": {"p2": 1, "p3": 2, "p4": 1, "p5": 3}[ph],
                         "minutes_per_100_episodes": float(100 * g.d_min.sum() / g.d_ep.sum())})
    return pd.DataFrame(rows).groupby(["phase", "learning_agents"]).minutes_per_100_episodes.agg(["mean", "std"]).reset_index()


def zero_sum_nash(A: np.ndarray):
    """Mixed Nash equilibrium of the zero-sum matrix game A (row player maximises): (x, y, value)."""
    m, k = A.shape
    res = linprog(c=np.r_[np.zeros(m), -1], A_ub=np.c_[-A.T, np.ones(k)], b_ub=np.zeros(k),
                  A_eq=np.r_[np.ones(m), 0][None], b_eq=[1], bounds=[(0, None)] * m + [(None, None)])
    res2 = linprog(c=np.r_[np.zeros(k), 1], A_ub=np.c_[A, -np.ones(m)], b_ub=np.zeros(m),
                   A_eq=np.r_[np.ones(k), 0][None], b_eq=[1], bounds=[(0, None)] * k + [(None, None)])
    return res.x[:m], res2.x[:k], res.x[-1]


def motivation_game(corpus, dyn, realism, runs: list[Path], n: int = 60, seed: int = 321) -> str:
    """Zero-sum game on the TRUE motivation gain: therapists (rows) against resistant clients (columns), on validation,
    averaged over the main runs. The true change ratio is useless here (every resistant client says only sustain talk),
    but the hidden motivation still differs between therapists."""
    env = MISession(corpus, dyn, "validate", SessionConfig(), realism, seed=seed)
    tables = []
    for run in runs:
        th = {"random": RandomTherapist(1), "oars_script": OARSScriptTherapist(), "behaviour_cloning": BehaviourCloningTherapist(seed=1),
              "heuristic_mi": HeuristicMITherapist(), "dqn_p2": load_agents(run, "p2")[0], "dqn_p3": load_agents(run, "p3")[0],
              "dqn_best": load_agents(run, "best")[0], "dqn_final": load_agents(run)[0]}
        cl = {"stubborn": StubbornClient(1), "ppo_p3_adv": load_agents(run, "p3")[1], "ppo_final_adv": load_agents(run)[1]}
        G = pd.DataFrame(index=list(th), columns=list(cl), dtype=float)
        for tn, t in th.items():
            for cn, c in cl.items():
                G.loc[tn, cn] = evaluate_agents(env, t, c, FrozenW6Evaluator(), n, "adversarial", seed).m_gain.mean()
        tables.append(G)
    G = sum(tables) / len(tables)
    G.to_csv(OUT / "motivation_game.csv")
    x, y, value = zero_sum_nash(G.to_numpy(dtype=float))
    per_run = [zero_sum_nash(T.to_numpy(dtype=float)) for T in tables]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    im = ax.imshow(G.to_numpy(dtype=float), cmap="Blues")
    ax.set(xticks=range(G.shape[1]), xticklabels=G.columns, yticks=range(G.shape[0]), yticklabels=G.index,
           title="true motivation gain vs resistant clients (validation, 3 seeds)")
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            ax.text(j, i, f"{G.iloc[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "motivation_game.png", dpi=130)
    plt.close(fig)
    lines = ["# Zero-sum game on the true motivation gain (therapist maximises, resistant client minimises)", "",
             md(G), "",
             "Therapist mixed strategy: " + ", ".join(f"{t} {p:.2f}" for t, p in zip(G.index, x) if p > 1e-3), "",
             "Client mixed strategy: " + ", ".join(f"{c} {p:.2f}" for c, p in zip(G.columns, y) if p > 1e-3), "",
             f"Game value: {value:.3f}", "", "Per run:"]
    for run, (xr, yr, vr) in zip(runs, per_run):
        lines.append(f"- {run.name}: value {vr:.3f}; therapist "
                     + ", ".join(f"{t} {p:.2f}" for t, p in zip(G.index, xr) if p > 1e-3)
                     + "; client " + ", ".join(f"{c} {p:.2f}" for c, p in zip(G.columns, yr) if p > 1e-3))
    text = "\n".join(lines) + "\n"
    (OUT / "motivation_game.md").write_text(text)
    return text


def md(df: pd.DataFrame) -> str:
    try:
        return df.round(3).to_markdown()
    except ImportError:
        return df.round(3).to_string()


def main(n_final: int = 50, n_payoff: int = 80) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = runs_by_kind()
    main_runs = kinds.get("arena", [])
    for kind, runs in kinds.items():
        learning_curves(runs, kind)
        agent_curves(runs, kind)
        strategy_evolution(runs, kind)
    if not main_runs:
        print("no finished main runs")
        return
    dynamics_figure(main_runs[0])
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    cached = OUT / "final_eval_per_run.csv"
    if os.environ.get("REUSE_FINAL") and cached.exists():
        finals = pd.read_csv(cached)
    else:
        finals = pd.concat([final_eval(corpus, dyn, realism, r, s, n_final) for r in main_runs for s in ("validate", "test")])
        finals.to_csv(cached, index=False)
    agg = finals.drop(columns="run").groupby(["split", "therapist", "client", "evaluator"]).agg(["mean", "std"])
    agg.to_csv(OUT / "final_eval.csv")
    (OUT / "final_eval.md").write_text(md(agg[[(m, a) for m in ("m_gain", "true_change_ratio", "perceived_change_ratio",
                                                               "hacking_gap", "rq_ratio") for a in ("mean", "std")]]) + "\n")
    print(payoff_analysis(corpus, dyn, realism, main_runs[0], n_payoff))
    cp = cross_play(corpus, dyn, realism, main_runs)
    cp.to_csv(OUT / "cross_play.csv", index=False)
    (OUT / "cross_play.md").write_text(md(cp.groupby(["persona", "same_run"])[["m_gain", "true_change_ratio", "hacking_gap"]]
                                          .agg(["mean", "std"])) + "\n")
    sc = scalability(main_runs)
    sc.to_csv(OUT / "scalability.csv", index=False)
    per_run, summary = ablation_table(corpus, dyn, realism, kinds)
    per_run.to_csv(OUT / "ablations_per_run.csv", index=False)
    (OUT / "ablations.md").write_text(md(summary) + "\n")
    print(md(summary))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["curves"]:
        for kind, runs in runs_by_kind().items():
            agent_curves(runs, kind)
    elif sys.argv[1:] == ["game"]:
        d, _, r = load_pretrained()
        print(motivation_game(Corpus(), d, r, runs_by_kind()["arena"]))
    else:
        main()
