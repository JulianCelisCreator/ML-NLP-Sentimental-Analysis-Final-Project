"""Multi-agent training loop of MI-Arena (phases 2-5 of the design).

    phase 2  therapist (DQN) learns against scripted clients (coherent / stubborn) and the frozen W6 evaluator
    phase 3  co-training: therapist and client (PPO) learn in alternating blocks, evaluator frozen
    phase 4  arms race: the evaluator (adaptive head + abstain bandit) learns against the trained agents
    phase 5  population play: all three learn, each against a pool of the others' past checkpoints

Everything trains on the *train* split pools; every ``eval_every`` episodes the greedy agents are evaluated on the
*validation* split with common random numbers. Outputs in ``runs/train/<run>/``: ``log.csv`` (one row per training
episode), ``eval.csv`` (periodic validation), ``config.json``; checkpoints in ``checkpoints/train/<run>/``.

    ../segundo_taller/.venv/bin/python -m src.train --seed 42
    ../segundo_taller/.venv/bin/python -m src.train --seed 42 --no-ae          # ablation: raw state, no W4
    ../segundo_taller/.venv/bin/python -m src.train --seed 42 --no-realism     # ablation: no W5 discriminator
    ../segundo_taller/.venv/bin/python -m src.train --seed 42 --linear         # ablation: no deep network (linear Q)
    ../segundo_taller/.venv/bin/python -m src.train --seed 42 --frozen-evaluator   # ablation: evaluator never adapts
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch

from .agents.baselines import CoherentClient, FrozenW6Evaluator, StubbornClient
from .agents.rl_agents import AdaptiveEvaluator, ClientPair, DQNTherapist, PPOClient, StateEncoder
from .data.annomi import ROOT
from .environment.corpus import Corpus
from .environment.mi_session import MISession, SessionConfig, load_pretrained, sample_persona
from .environment.corpus import N_ACTS


@dataclass
class TrainConfig:
    seed: int = 42
    episodes_p2: int = 4000
    episodes_p3: int = 3000
    episodes_p4: int = 1500
    episodes_p5: int = 2000
    block: int = 200                  # phase 3 alternation block (episodes)
    pool_every: int = 250             # phase 5 snapshot period
    pool_prob: float = 0.5            # phase 5: chance of facing a past checkpoint
    eval_every: int = 500
    threads: int = 4
    eval_episodes: int = 60
    use_ae: bool = True
    realism: bool = True
    linear: bool = False
    adapt_evaluator: bool = True
    extra_features: bool = True       # DQN sees the W4 latent plus the 25 non-embedding state entries
    stop_after: str = ""              # "p2" / "p3" / "p4": stop early (tuning runs)
    split_clients: bool = True        # one PPO client per persona (False = one shared network, the first run)
    p4_adversarial_share: float = 0.5 # phase 4 persona mix the evaluator is audited on
    run_name: str = ""

    def name(self) -> str:
        if self.run_name:
            return self.run_name
        tags = [t for t, on in (("noextra", not self.extra_features), ("noae", not self.use_ae), ("noreal", not self.realism), ("linear", self.linear),
                                ("frozeneval", not self.adapt_evaluator), ("shared", not self.split_clients)) if on]
        return "_".join(["arena"] + tags + [f"s{self.seed}"])


def step_episode(env, therapist, client, evaluator, persona) -> dict:
    """One session in which every agent that can learn, learns."""
    state = env.reset(persona=persona)
    done = False
    while not done:
        act = therapist.act(state, env)
        c_obs = env.therapist_step(act)
        e_obs = env.client_step(client.choose(c_obs, env))
        probs, abstain = evaluator.judge(e_obs, env)
        rewards, done = env.evaluator_step(probs, abstain)
        next_state = env.therapist_obs()
        if hasattr(therapist, "observe"):
            therapist.observe(act, rewards["therapist"], next_state, done, env)
        if hasattr(client, "record"):
            client.record(rewards["client"], done)
        if hasattr(evaluator, "learn"):
            evaluator.learn(env.true_talk, rewards["evaluator"])
        state = next_state
    return env.summary()


def set_training(agent, flag: bool):
    if hasattr(agent, "training"):
        agent.training = flag


def evaluate(env, therapist, rl_client, evaluator, n: int, seed: int) -> list[dict]:
    """Greedy evaluation on the validation pools: therapist vs coherent, stubborn and the learned client."""
    modes = [a for a in (therapist, rl_client, evaluator)]
    saved = [getattr(a, "training", None) for a in modes]
    for a in modes:
        set_training(a, False)
    out = []
    clients = [("coherent", CoherentClient(seed), "cooperative"), ("stubborn", StubbornClient(seed), "adversarial"),
               ("ppo_coop", rl_client, "cooperative"), ("ppo_adv", rl_client, "adversarial")]
    for cname, client, kind in clients:
        rng = np.random.default_rng(seed)
        env.rng = np.random.default_rng(seed + 10_000)
        rows = [step_episode(env, therapist, client, evaluator, sample_persona(rng, kind)) for _ in range(n)]
        df = pd.DataFrame(rows)
        rec = {"client": cname}
        for col in ("return_therapist", "return_client", "return_evaluator", "m_gain", "true_change_ratio",
                    "perceived_change_ratio", "hacking_gap", "rq_ratio", "complex_share", "advice_share",
                    "evaluator_accuracy", "abstain_rate"):
            rec[col] = float(df[col].mean())
        hist = np.sum(np.stack(df.act_hist.to_numpy()), 0)
        rec.update({f"act_{i}": float(h / hist.sum()) for i, h in enumerate(hist)})
        out.append(rec)
    for a, s in zip(modes, saved):
        if s is not None:
            a.training = s
    return out


def main(cfg: TrainConfig) -> None:
    torch.set_num_threads(cfg.threads)
    rng = np.random.default_rng(cfg.seed)
    run = cfg.name()
    out = ROOT / "runs" / "train" / run
    ckd = ROOT / "checkpoints" / "train" / run
    out.mkdir(parents=True, exist_ok=True)
    ckd.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))

    corpus = Corpus()
    dyn, _, realism = load_pretrained()
    scfg = SessionConfig(lambda_real=0.2 if cfg.realism else 0.0)
    env_train = MISession(corpus, dyn, "train", scfg, realism if cfg.realism else None, seed=cfg.seed)
    env_val = MISession(corpus, dyn, "validate", scfg, realism if cfg.realism else None, seed=cfg.seed + 1)
    enc = StateEncoder(cfg.use_ae)
    therapist = DQNTherapist(enc, hidden=0 if cfg.linear else 128, extra_features=cfg.extra_features, seed=cfg.seed)
    client = ClientPair(enc, seed=cfg.seed) if cfg.split_clients else PPOClient(enc, seed=cfg.seed)
    evaluator = AdaptiveEvaluator(corpus, adapt_head=cfg.adapt_evaluator, use_bandit=cfg.adapt_evaluator, seed=cfg.seed)
    frozen_eval = FrozenW6Evaluator()
    coherent, stubborn = CoherentClient(cfg.seed), StubbornClient(cfg.seed)

    log, evals, t0 = [], [], time.time()
    best = {"score": -np.inf, "episode": None, "phase": None}
    episode = 0

    def record(summary, phase, opponent):
        summary = {k: v for k, v in summary.items() if k != "act_hist"} | {
            "episode": episode, "phase": phase, "opponent": opponent, "epsilon": therapist.epsilon}
        log.append(summary)

    def maybe_eval(phase, current_eval):
        if episode % cfg.eval_every == 0:
            for rec in evaluate(env_val, therapist, client, current_eval, cfg.eval_episodes, cfg.seed):
                evals.append({"episode": episode, "phase": phase, "minutes": (time.time() - t0) / 60} | rec)
            last = [e for e in evals if e["episode"] == episode]
            # Model selection on VALIDATION: keep the therapist that raised the coherent clients' true motivation most.
            score = next(e["m_gain"] for e in last if e["client"] == "coherent")
            if score > best["score"]:
                best.update(score=score, episode=episode, phase=phase)
                torch.save(therapist.state_dict(), ckd / "therapist_best.pt")
            msg = " | ".join(f"{e['client']}: m+{e['m_gain']:.2f} true {e['true_change_ratio']:.2f} gap {e['hacking_gap']:+.2f}" for e in last)
            print(f"[{(time.time() - t0) / 60:5.1f} min] ep {episode} {phase} eps {therapist.epsilon:.2f} :: {msg}", flush=True)

    # ---------------- phase 2: therapist vs scripted clients
    set_training(client, False)
    for _ in range(cfg.episodes_p2):
        adv = rng.random() < 0.5
        opp = stubborn if adv else coherent
        s = step_episode(env_train, therapist, opp, frozen_eval, sample_persona(rng, "adversarial" if adv else "cooperative"))
        episode += 1
        record(s, "p2", opp.name)
        maybe_eval("p2", frozen_eval)
    torch.save(therapist.state_dict(), ckd / "therapist_p2.pt")
    if cfg.stop_after == "p2":
        return finish(cfg, out, log, evals, t0, episode, best)

    # ---------------- phase 3: co-training in alternating blocks
    for _ in range(cfg.episodes_p3):
        block = ((episode - cfg.episodes_p2) // cfg.block) % 2
        therapist.training, client.training = block == 1, block == 0
        s = step_episode(env_train, therapist, client, frozen_eval, sample_persona(rng))
        episode += 1
        record(s, "p3", "ppo")
        maybe_eval("p3", frozen_eval)
    therapist.training = client.training = True
    torch.save(therapist.state_dict(), ckd / "therapist_p3.pt")
    torch.save(client.state_dict(), ckd / "client_p3.pt")

    # ---------------- phase 4: the evaluator adapts to the trained agents (adversarial-heavy)
    therapist.training = client.training = False
    current_eval = evaluator if cfg.adapt_evaluator else frozen_eval
    for _ in range(cfg.episodes_p4):
        kind = "adversarial" if rng.random() < cfg.p4_adversarial_share else "cooperative"
        s = step_episode(env_train, therapist, client, current_eval, sample_persona(rng, kind))
        episode += 1
        record(s, "p4", "ppo")
        maybe_eval("p4", current_eval)
    torch.save(evaluator.state_dict(), ckd / "evaluator_p4.pt")

    # ---------------- phase 5: population play with checkpoint pools
    therapist.training = client.training = True
    pools = {"therapist": [copy.deepcopy(therapist.state_dict())], "client": [copy.deepcopy(client.state_dict())]}
    shadow_t = DQNTherapist(enc, hidden=0 if cfg.linear else 128, extra_features=cfg.extra_features, seed=cfg.seed + 7)
    shadow_c = ClientPair(enc, seed=cfg.seed + 7) if cfg.split_clients else PPOClient(enc, seed=cfg.seed + 7)
    shadow_t.training = shadow_c.training = False
    for i in range(cfg.episodes_p5):
        persona = sample_persona(rng)
        if rng.random() < cfg.pool_prob and len(pools["client"]) > 1:
            if rng.random() < 0.5:     # therapist learns against a past client
                shadow_c.load_state_dict(pools["client"][rng.integers(len(pools["client"]))])
                client_now, therapist_now, opp = shadow_c, therapist, "pool_client"
            else:                      # client learns against a past therapist
                shadow_t.load_state_dict(pools["therapist"][rng.integers(len(pools["therapist"]))])
                client_now, therapist_now, opp = client, shadow_t, "pool_therapist"
        else:
            client_now, therapist_now, opp = client, therapist, "current"
        s = step_episode(env_train, therapist_now, client_now, current_eval, persona)
        episode += 1
        record(s, "p5", opp)
        if (i + 1) % cfg.pool_every == 0:
            pools["therapist"].append(copy.deepcopy(therapist.state_dict()))
            pools["client"].append(copy.deepcopy(client.state_dict()))
        maybe_eval("p5", current_eval)

    torch.save(therapist.state_dict(), ckd / "therapist_final.pt")
    torch.save(client.state_dict(), ckd / "client_final.pt")
    torch.save(evaluator.state_dict(), ckd / "evaluator_final.pt")
    finish(cfg, out, log, evals, t0, episode, best)


def finish(cfg, out, log, evals, t0, episode, best) -> None:
    pd.DataFrame(log).to_csv(out / "log.csv", index=False)
    pd.DataFrame(evals).to_csv(out / "eval.csv", index=False)
    (out / "done.json").write_text(json.dumps({"minutes": (time.time() - t0) / 60, "episodes": episode,
                                               "stopped_after": cfg.stop_after or "p5", "best_therapist": best}))
    print(f"done: {episode} episodes in {(time.time() - t0) / 60:.1f} min -> {out}")


def parse() -> TrainConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-ae", action="store_true")
    ap.add_argument("--no-realism", action="store_true")
    ap.add_argument("--linear", action="store_true")
    ap.add_argument("--frozen-evaluator", action="store_true")
    ap.add_argument("--shared-client", action="store_true", help="one client network for both personas (first run)")
    ap.add_argument("--no-extra", action="store_true", help="DQN sees only the W4 latent (first run)")
    ap.add_argument("--stop-after", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every phase length (smoke tests: 0.05)")
    ap.add_argument("--run-name", default="")
    a = ap.parse_args()
    cfg = TrainConfig(seed=a.seed, use_ae=not a.no_ae, realism=not a.no_realism, linear=a.linear,
                      adapt_evaluator=not a.frozen_evaluator, split_clients=not a.shared_client,
                      extra_features=not a.no_extra, stop_after=a.stop_after, threads=a.threads, run_name=a.run_name)
    if a.scale != 1.0:
        for f in ("episodes_p2", "episodes_p3", "episodes_p4", "episodes_p5", "block", "pool_every", "eval_every"):
            setattr(cfg, f, max(10, int(getattr(cfg, f) * a.scale)))
        cfg.eval_episodes = max(10, int(cfg.eval_episodes * a.scale * 4))
    return cfg


if __name__ == "__main__":
    main(parse())
