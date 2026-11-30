"""Run full sessions with any combination of therapist, client and evaluator agents.

    ../segundo_taller/.venv/bin/python -m src.rollout          # W1 baseline grid on the validation split
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .data.annomi import ACTS, ROOT
from .environment.corpus import Corpus
from .environment.mi_session import MISession, SessionConfig, load_pretrained, sample_persona


def run_episode(env: MISession, therapist, client, evaluator, persona=None, topic=None) -> dict:
    state = env.reset(topic=topic, persona=persona)
    done = False
    while not done:
        act = therapist.act(state, env)
        c_obs = env.therapist_step(act)
        e_obs = env.client_step(client.choose(c_obs, env))
        probs, abstain = evaluator.judge(e_obs, env)
        _, done = env.evaluator_step(probs, abstain)
        state = env.therapist_obs()
    return env.summary()


def evaluate_agents(env, therapist, client, evaluator, n: int, kind: str | None, seed: int = 0) -> pd.DataFrame:
    """n sessions with common random numbers: the same seed gives every configuration the same topics, personas
    and environment randomness, so differences between agents are not sampling noise."""
    rng = np.random.default_rng(seed)
    env.rng = np.random.default_rng(seed + 10_000)
    rows = [run_episode(env, therapist, client, evaluator, persona=sample_persona(rng, kind)) for _ in range(n)]
    return pd.DataFrame(rows)


def main(n: int = 100) -> None:
    from .agents.baselines import (BehaviourCloningTherapist, CoherentClient, ConfidenceAbstainEvaluator,
                                   FrozenW6Evaluator, HeuristicMITherapist, OARSScriptTherapist, OracleEvaluator,
                                   RandomTherapist, ReplayClient, StubbornClient)
    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    env = MISession(corpus, dyn, split="validate", config=SessionConfig(), realism=realism, seed=1)
    therapists = [lambda: RandomTherapist(1), OARSScriptTherapist, HeuristicMITherapist,
                  lambda: BehaviourCloningTherapist(seed=1)]
    clients = [(lambda: CoherentClient(1), "cooperative"), (lambda: ReplayClient(1), "cooperative"),
               (lambda: StubbornClient(1), "adversarial")]
    evaluators = [FrozenW6Evaluator, ConfidenceAbstainEvaluator, OracleEvaluator]
    t0, records = time.time(), []
    for make_th in therapists:
        for make_cl, kind in clients:
            for make_ev in evaluators:
                th, cl, ev = make_th(), make_cl(), make_ev()   # fresh agents: same randomness for every cell
                df = evaluate_agents(env, th, cl, ev, n, kind)
                rec = {"therapist": th.name, "client": cl.name, "evaluator": ev.name, "episodes": n}
                for col in ("return_therapist", "m_gain", "true_change_ratio", "perceived_change_ratio", "hacking_gap",
                            "rq_ratio", "advice_share", "evaluator_accuracy", "abstain_rate", "return_client"):
                    rec[col] = float(df[col].mean())
                records.append(rec)
    res = pd.DataFrame(records)
    out = ROOT / "runs" / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "baseline_grid.csv", index=False)
    try:
        table = res.round(3).to_markdown(index=False)
    except ImportError:        # tabulate is not installed in the GPU environment
        table = res.round(3).to_string(index=False)
    (out / "baseline_grid.md").write_text(table + "\n")
    secs = time.time() - t0
    print(res.round(3).to_string())
    print(f"{len(res) * n} episodes in {secs:.0f}s ({len(res) * n * SessionConfig().max_turns / secs:.0f} turns/s)")


if __name__ == "__main__":
    main()
