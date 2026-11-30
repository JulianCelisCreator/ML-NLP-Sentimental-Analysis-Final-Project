"""Phase 1 (warm-up): fit everything that is learned from real AnnoMI sessions before the agents interact.

* W2 client dynamics   P(talk type | state, act): how a realistic client reacts to each MI act.
* W4 autoencoder       compress the 89-d raw dialogue state to a 16-d latent (compared with PCA-16).
* W5 discriminator     real vs simulated client responses (pre-trained against a replay client).
* W1 behaviour cloning logistic regression imitating high-quality therapists (a baseline therapist policy).

Real states come from ``replay_real_sessions`` on the train split; validation sessions are used for early
stopping and reported metrics. Outputs: ``checkpoints/pretrain/*`` and ``runs/pretrain/metrics.json``.

    ../segundo_taller/.venv/bin/python -m src.pretrain
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss, roc_auc_score
from torch import nn

from .agents.networks import ClientDynamics, RealismDiscriminator, StateAutoencoder
from .data.annomi import ACTS, ROOT, TALK_TYPES
from .environment.corpus import N_ACTS, N_TALK, STATE_DIM, Corpus, replay_real_sessions

CKPT = ROOT / "checkpoints" / "pretrain"
RUNS = ROOT / "runs" / "pretrain"
SEED = 42


def response_features(corpus: Corpus, rows: np.ndarray, talk: np.ndarray) -> np.ndarray:
    """Client response descriptor: PCA embedding (32) + talk-type one-hot (3) + log length (1)."""
    onehot = np.eye(N_TALK, dtype=np.float32)[talk]
    length = np.log1p(corpus.n_words[rows]).astype(np.float32)[:, None] / 4
    return np.concatenate([corpus.pca_emb[rows], onehot, length], 1)


RESP_DIM = 32 + N_TALK + 1


def fit_classifier(model, loss_fn, batches_fn, val_fn, epochs=200, lr=1e-3, patience=15, wd=1e-4):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best, best_state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for args in batches_fn():
            loss = loss_fn(*args)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(val_fn())
        if v < best - 1e-5:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return best


def main() -> None:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    CKPT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    corpus = Corpus()
    rep = {s: replay_real_sessions(corpus, s) for s in ("train", "validate")}
    S = {s: torch.tensor(np.stack(r.state.to_numpy()), device=dev) for s, r in rep.items()}
    A = {s: torch.tensor(r.act.to_numpy(), device=dev) for s, r in rep.items()}
    Y = {s: torch.tensor(r.talk.to_numpy(), device=dev) for s, r in rep.items()}
    metrics = {"n_exchanges": {s: len(r) for s, r in rep.items()}}

    def batches(n, bs=128):
        perm = torch.randperm(n, device=dev)
        return [perm[i:i + bs] for i in range(0, n, bs)]

    # ---------------- W2: client dynamics
    dyn = ClientDynamics(STATE_DIM, N_ACTS).to(dev)
    freq = torch.bincount(Y["train"], minlength=N_TALK).float()
    ce = nn.CrossEntropyLoss()
    fit_classifier(dyn, lambda b: ce(dyn(S["train"][b], A["train"][b]), Y["train"][b]),
                   lambda: [(b,) for b in batches(len(Y["train"]))],
                   lambda: ce(dyn(S["validate"], A["validate"]), Y["validate"]))
    with torch.no_grad():
        pv = torch.softmax(dyn(S["validate"], A["validate"]), -1).cpu().numpy()
    yv = Y["validate"].cpu().numpy()
    # Baselines: class prior and act-only empirical P(talk | act) (a W1-style lookup table).
    yt, at = Y["train"].cpu().numpy(), A["train"].cpu().numpy()
    prior = np.bincount(yt, minlength=3) / len(yt)
    table = np.stack([(np.bincount(yt[at == a], minlength=3) + 1) / ((at == a).sum() + 3) for a in range(N_ACTS)])
    av = A["validate"].cpu().numpy()
    metrics["dynamics"] = {
        "val_log_loss": float(log_loss(yv, pv, labels=[0, 1, 2])),
        "val_log_loss_prior": float(log_loss(yv, np.tile(prior, (len(yv), 1)), labels=[0, 1, 2])),
        "val_log_loss_act_table": float(log_loss(yv, table[av], labels=[0, 1, 2])),
        "val_macro_f1_argmax": float(f1_score(yv, pv.argmax(1), average="macro")),
        "p_talk_given_act_model_mean": {ACTS[a]: pv[av == a].mean(0).round(3).tolist() for a in range(N_ACTS) if (av == a).any()},
    }
    torch.save({"state_dict": dyn.state_dict(), "state_dim": STATE_DIM}, CKPT / "dynamics.pt")

    # ---------------- W4: dialogue-state autoencoder
    ae = StateAutoencoder(STATE_DIM).to(dev)
    mse = nn.MSELoss()
    fit_classifier(ae, lambda b: mse(ae(S["train"][b])[0], S["train"][b]),
                   lambda: [(b,) for b in batches(len(Y["train"]))],
                   lambda: mse(ae(S["validate"])[0], S["validate"]), lr=2e-3, epochs=400, patience=30)
    with torch.no_grad():
        ae_val = float(mse(ae(S["validate"])[0], S["validate"]))
    pca = PCA(16, random_state=SEED).fit(S["train"].cpu().numpy())
    xv = S["validate"].cpu().numpy()
    pca_val = float(((pca.inverse_transform(pca.transform(xv)) - xv) ** 2).mean())
    metrics["autoencoder"] = {"latent": 16, "val_mse": ae_val, "val_mse_pca16": pca_val,
                              "val_mse_zero": float((xv ** 2).mean())}
    torch.save({"state_dict": ae.state_dict(), "state_dim": STATE_DIM, "latent": 16}, CKPT / "autoencoder.pt")

    # ---------------- W5: realism discriminator against a replay client
    def fake_responses(split):
        r = rep[split]
        acts = r.act.to_numpy()
        talk = np.array([rng.choice(3, p=table[a]) for a in acts])
        rows = np.array([corpus.retrieve(split, "client", int(t), tp, None, k=1, rng=rng)[0]
                         for t, tp in zip(talk, r.topic)])
        return rows, talk

    real_resp = {s: torch.tensor(response_features(corpus, rep[s].client_row.to_numpy(), rep[s].talk.to_numpy()), device=dev)
                 for s in rep}
    fr = {s: fake_responses(s) for s in rep}
    fake_resp = {s: torch.tensor(response_features(corpus, *fr[s]), device=dev) for s in rep}
    disc = RealismDiscriminator(STATE_DIM, N_ACTS, RESP_DIM).to(dev)
    bce = nn.BCEWithLogitsLoss()

    def disc_loss(b, split="train"):
        real = disc(S[split][b], A[split][b], real_resp[split][b])
        fake = disc(S[split][b], A[split][b], fake_resp[split][b])
        return bce(real, torch.full_like(real, 0.9)) + bce(fake, torch.zeros_like(fake))

    fit_classifier(disc, disc_loss, lambda: [(b,) for b in batches(len(Y["train"]))],
                   lambda: disc_loss(torch.arange(len(Y["validate"]), device=dev), "validate"))
    with torch.no_grad():
        sr = torch.sigmoid(disc(S["validate"], A["validate"], real_resp["validate"])).cpu().numpy()
        sf = torch.sigmoid(disc(S["validate"], A["validate"], fake_resp["validate"])).cpu().numpy()
    metrics["discriminator"] = {"val_auc_real_vs_replay": float(roc_auc_score(np.r_[np.ones_like(sr), np.zeros_like(sf)], np.r_[sr, sf])),
                                "val_mean_D_real": float(sr.mean()), "val_mean_D_fake": float(sf.mean())}
    torch.save({"state_dict": disc.state_dict(), "state_dim": STATE_DIM, "resp_dim": RESP_DIM}, CKPT / "discriminator.pt")

    # ---------------- W1: behaviour cloning of high-quality therapists
    hq = rep["train"].mi_quality.eq("high").to_numpy()
    Xtr, ytr = np.stack(rep["train"].state.to_numpy())[hq], rep["train"].act.to_numpy()[hq]
    bc = LogisticRegression(max_iter=3000, C=0.5).fit(Xtr, ytr)
    hv = rep["validate"].mi_quality.eq("high").to_numpy()
    Xv, yv_act = np.stack(rep["validate"].state.to_numpy())[hv], rep["validate"].act.to_numpy()[hv]
    pred = bc.predict(Xv)
    metrics["behaviour_cloning"] = {"val_accuracy": float((pred == yv_act).mean()),
                                    "val_macro_f1": float(f1_score(yv_act, pred, average="macro")),
                                    "val_majority_accuracy": float((yv_act == np.bincount(ytr).argmax()).mean())}
    with open(CKPT / "behaviour_cloning.pkl", "wb") as f:
        pickle.dump(bc, f)

    metrics["act_table_p_talk_given_act"] = {ACTS[a]: table[a].round(3).tolist() for a in range(N_ACTS)}
    metrics["minutes"] = (time.time() - t0) / 60
    (RUNS / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("act_table_p_talk_given_act",)}, indent=1))


if __name__ == "__main__":
    main()
