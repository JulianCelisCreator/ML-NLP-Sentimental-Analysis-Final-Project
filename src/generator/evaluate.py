"""Evaluate the therapist generator on held-out validation sessions (GPU).

    ../segundo_taller/.venv/bin/python -m src.generator.evaluate     # -> runs/generator/evaluation.{md,csv}

For every therapist turn of the high-quality validation sessions we compare four ways of producing the sentence for
the same act and the same context:
    real       the expert counsellor's actual sentence (reference),
    retrieval  what the training environment does: a real sentence of that act from another session,
    zero-shot  the base model (Qwen2.5-1.5B-Instruct) with the act instruction,
    fine-tuned the same model after fine-tuning on the training sessions.

Metrics:
- act fidelity: an act classifier (logistic regression on frozen roberta-base sentence vectors, trained on real training
  sentences) labels each produced sentence; fidelity = share labelled with the act that was asked for;
- MI-inconsistent language: share of sentences with directive phrases ("you need to", "you should", "you must"...);
- reflections asked as questions: share of reflection turns that end with "?" (a reflection is a statement);
- context similarity: cosine between the produced sentence and the real one (same act, same context);
- length in words and distinct-2 (lexical diversity).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer

from ..data.annomi import ACTS, ROOT
from ..data.cache import BASE, normalize
from .model import BASE_MODEL, FINETUNED, TherapistGenerator, training_examples, violates

OUT = ROOT / "runs" / "generator"
DIRECTIVE = re.compile(r"\byou (need to|should|must|have to|'ve got to|got to)\b|\bi (want|need) you to\b", re.I)
REFLECTIONS = {"simple_reflection", "complex_reflection"}
N_EVAL = 400


@torch.no_grad()
def embed(texts, tok, model, device, batch=64) -> np.ndarray:
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([normalize(t) for t in texts[i:i + batch]], padding=True, truncation=True, max_length=128,
                  return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu().numpy())
    return np.concatenate(out)


def distinct2(texts) -> float:
    grams = [tuple(t.lower().split()[i:i + 2]) for t in texts for i in range(max(0, len(t.split()) - 1))]
    return len(set(grams)) / max(1, len(grams))


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    utt = pd.read_parquet(ROOT / "data" / "cache" / "utterances.parquet")
    emb = np.load(ROOT / "data" / "cache" / "sent_emb.npy").astype(np.float32)

    # act classifier on real training therapist sentences (all qualities, >= 3 words)
    ok = utt.interlocutor.eq("therapist") & utt.act_id.notna() & (utt.n_words >= 3)
    tr = (ok & utt.split.eq("train")).to_numpy()
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(emb[tr], utt.act_id[tr].astype(int))

    ex = training_examples(utt, "validate")
    rng = np.random.default_rng(0)
    ex = [ex[i] for i in rng.choice(len(ex), size=min(N_EVAL, len(ex)), replace=False)]
    acts = [e["act"] for e in ex]

    # retrieval: a real sentence of the same act from a different (training) session, as the environment does
    pool = {a: utt.text[(ok & utt.split.eq("train")).to_numpy() & utt.act_id.eq(i).to_numpy()].tolist()
            for i, a in enumerate(ACTS)}
    retrieval = [pool[a][rng.integers(len(pool[a]))] for a in acts]

    outputs = {"real (expert)": [e["target"] for e in ex], "retrieval": retrieval}
    old = ROOT / "checkpoints" / "generator_qwen0.5b"
    sources = [("zero-shot", BASE_MODEL, False), ("fine-tuned", FINETUNED, True)]
    if old.exists():
        sources.append(("0.5B fine-tuned", old, True))
    for name, src, with_rules in sources:
        g = TherapistGenerator(src, device=device)
        outputs[name] = g.batch_generate(ex, seed=0)
        if with_rules:   # + MI-rule reranking: resample the sentences that break a rule (up to 3 more times)
            fixed = list(outputs[name])
            for r in range(1, 4):
                bad = [i for i, t in enumerate(fixed) if violates(ex[i]["act"], t)]
                if not bad:
                    break
                for i, t in zip(bad, g.batch_generate([ex[i] for i in bad], seed=r)):
                    fixed[i] = t
            outputs[f"{name} + MI rules"] = fixed
        del g
        torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(BASE)
    rb = AutoModel.from_pretrained(BASE).to(device).eval()
    vecs = {k: embed(v, tok, rb, device) for k, v in outputs.items()}
    ref = vecs["real (expert)"] / np.linalg.norm(vecs["real (expert)"], axis=1, keepdims=True)
    want = np.array([ACTS.index(a) for a in acts])
    refl = np.array([a in REFLECTIONS for a in acts])
    rows = []
    for k, texts in outputs.items():
        v = vecs[k] / np.linalg.norm(vecs[k], axis=1, keepdims=True)
        rows.append({"source": k,
                     "act fidelity": float((clf.predict(vecs[k]) == want).mean()),
                     "directive language": float(np.mean([bool(DIRECTIVE.search(t)) for t in texts])),
                     "reflections asked as questions": float(np.mean([t.strip().endswith("?") for t, r in zip(texts, refl) if r])),
                     "similarity to expert sentence": float((v * ref).sum(1).mean()),
                     "words": float(np.mean([len(t.split()) for t in texts])),
                     "distinct-2": distinct2(texts)})
    table = pd.DataFrame(rows).set_index("source")
    table.to_csv(OUT / "evaluation.csv")
    samples = pd.DataFrame({"act": acts, "client said": [e["history"][-1][1] for e in ex]} | outputs)
    samples.to_csv(OUT / "samples.csv", index=False)
    log = pd.read_csv(OUT / "training_log.csv") if (OUT / "training_log.csv").exists() else None
    lines = ["# Therapist generator: evaluation on held-out validation sessions", "",
             f"{len(ex)} therapist turns of high-quality validation sessions; act classifier accuracy on real "
             "validation sentences gives the ceiling of 'act fidelity'.", "", table.round(3).to_string(), ""]
    if log is not None:
        lines += ["## Validation loss and perplexity (epoch 0 = zero-shot base model)", "", log.round(3).to_string(), ""]
    lines += ["## Examples", ""]
    for _, r in samples.head(12).iterrows():
        lines += [f"- **{r['act']}** — client: “{r['client said'][:120]}”",
                  f"  - expert: {r['real (expert)'][:160]}", f"  - zero-shot: {r['zero-shot'][:160]}",
                  f"  - fine-tuned: {r['fine-tuned'][:160]}", f"  - fine-tuned + MI rules: {r['fine-tuned + MI rules'][:160]}"]
    (OUT / "evaluation.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
