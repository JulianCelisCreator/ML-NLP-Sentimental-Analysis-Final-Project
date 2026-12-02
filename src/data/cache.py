"""Pre-compute every neural representation the environment needs, once (GPU recommended).

Outputs in ``data/cache/``:

* ``utterances.parquet``  the table from ``src.data.annomi.load_utterances`` (row order = array order).
* ``sent_emb.npy``        (n, 768) float16: frozen ``roberta-base`` mean-pooled sentence embeddings of every
                          utterance. Used for the dialogue state (W4 autoencoder input) and for retrieval.
* ``eval_probs.npy``      (n, 3) float32: talk-type probabilities (sustain, neutral, change) of the Workshop 6
                          evaluator for every utterance (meaningful for client rows).
* ``eval_feats.npy``      (n, 768) float16: the evaluator's ``<s>`` features (input of its adaptive head).
* ``eval_head.npz``       the evaluator's linear head (weight 3x768, bias 3): the adaptive head starts from it.

The evaluator is the Workshop 6 selected model (roberta-base fully fine-tuned on AnnoMI client utterances,
no context; test macro-F1 0.586 for this seed). Its checkpoint is a release asset of the W6 repository; by
default it is read from ``../sexto_taller/checkpoints/final_rbase_full_ctx0_s43.pt``.

    ../segundo_taller/.venv/bin/python -m src.data.cache [--evaluator PATH]
"""

from __future__ import annotations

import os
import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from transformers.utils import logging as hf_logging

from .annomi import ROOT, load_utterances

CACHE_DIR = ROOT / "data" / "cache"
W6_CHECKPOINT = "final_rbase_full_ctx0_s43.pt"
_EVALUATOR_PLACES = [ROOT / "checkpoints" / "w6" / W6_CHECKPOINT,                       # inside this repository
                     ROOT.parent / "sexto_taller" / "checkpoints" / W6_CHECKPOINT]      # next to the Workshop 6 repo
DEFAULT_EVALUATOR = Path(os.environ["LUMA_W6_CHECKPOINT"]) if os.environ.get("LUMA_W6_CHECKPOINT") else \
    next((p for p in _EVALUATOR_PLACES if p.exists()), _EVALUATOR_PLACES[0])
BASE = "roberta-base"
_PUNCT = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": " -- ", "–": " -- "})
hf_logging.set_verbosity_error()


def normalize(text: str) -> str:
    """Same normalisation as the Workshop 6 evaluator was trained with (keep cues and fillers)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).translate(_PUNCT)).strip()


class TalkTypeClassifier(nn.Module):
    """Layout of the Workshop 6 model (encoder + dropout + linear head on <s>)."""

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(encoder.config.hidden_size, 3)


@torch.no_grad()
def encode(texts, tok, fn, device, batch=128, max_len=128):
    order = np.argsort([len(t) for t in texts])
    outs = [None] * len(texts)
    for i in range(0, len(order), batch):
        idx = order[i:i + batch]
        enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        res = fn(enc)
        for k, j in enumerate(idx):
            outs[j] = tuple(r[k] for r in res)
    return [np.stack([o[m] for o in outs]) for m in range(len(outs[0]))]


def main(evaluator: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    utt = load_utterances()
    texts = [normalize(t) for t in utt.text]
    utt.to_parquet(CACHE_DIR / "utterances.parquet")
    tok = AutoTokenizer.from_pretrained(BASE)

    base = AutoModel.from_pretrained(BASE).to(device).eval()

    def sentence(enc):
        h = base(**enc).last_hidden_state.float()
        m = enc["attention_mask"].unsqueeze(-1).float()
        return ((h * m).sum(1) / m.sum(1)).cpu().numpy(),

    (emb,) = encode(texts, tok, sentence, device)
    np.save(CACHE_DIR / "sent_emb.npy", emb.astype(np.float16))
    del base
    print(f"sentence embeddings {emb.shape}")

    ckpt = torch.load(evaluator, map_location="cpu", weights_only=False)
    assert ckpt["labels"] == ["sustain", "neutral", "change"], ckpt["labels"]
    model = TalkTypeClassifier(AutoModel.from_config(AutoConfig.from_pretrained(BASE)))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    def evaluate(enc):
        feats = model.encoder(**enc).last_hidden_state[:, 0].float()
        probs = torch.softmax(model.classifier(feats), -1)
        return probs.cpu().numpy(), feats.cpu().numpy()

    np.savez(CACHE_DIR / "eval_head.npz", weight=model.classifier.weight.detach().cpu().numpy(),
             bias=model.classifier.bias.detach().cpu().numpy())
    probs, feats = encode(texts, tok, evaluate, device)
    np.save(CACHE_DIR / "eval_probs.npy", probs.astype(np.float32))
    np.save(CACHE_DIR / "eval_feats.npy", feats.astype(np.float16))

    # Sanity check: the evaluator must reproduce its Workshop 6 test score on the same split.
    from sklearn.metrics import f1_score
    for split in ("validate", "test"):
        m = (utt.interlocutor == "client") & (utt.split == split)
        y = utt.loc[m, "talk_id"].astype(int).to_numpy()
        print(f"evaluator {split} macro-F1 {f1_score(y, probs[m.to_numpy()].argmax(1), average='macro'):.4f}")
    print(f"cache written to {CACHE_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluator", type=Path, default=DEFAULT_EVALUATOR)
    main(ap.parse_args().evaluator)
