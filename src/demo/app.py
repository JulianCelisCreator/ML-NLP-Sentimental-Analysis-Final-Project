"""LUMA interactive demo, two tabs:
- "Watch the agents": a simulated session between the trained (or scripted) agents, turn by turn (arena_view.py);
- "Talk to the therapist": a human plays the client; the trained therapist and evaluator agents respond.

    poetry install --with demo
    .venv/bin/python -m src.demo.app            # opens http://127.0.0.1:7860 (local only, no external API)

Pipeline for every message the user types:
    1. safety layer: crisis phrases stop the session and show help lines;
    2. perception (W2/W6): roberta-base sentence vector + the Workshop 6 talk-type classifier, with the evaluator agent's
       adapted head when a trained run is available;
    3. dialogue state (the same 89-d layout the agents were trained on), compressed by the W4 autoencoder;
    4. the therapist agent (DQN) picks an MI act;
    5. the W2 transformer generator (Qwen2.5-0.5B-Instruct fine-tuned on AnnoMI, src/generator/) writes the sentence for
       that act from the dialogue so far; alternatively, retrieval picks the real AnnoMI therapist sentence of that act
       whose preceding client turn is closest to what the user wrote.

Research prototype for a university course: it is not therapy and must not be used with real clients.
"""

from __future__ import annotations

import re
from pathlib import Path

import gradio as gr
import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..agents.baselines import HeuristicMITherapist
from ..agents.rl_agents import DQNTherapist, StateEncoder
from ..data.annomi import ACTS, ROOT, TALK_TYPES
from ..data.cache import BASE, DEFAULT_EVALUATOR, TalkTypeClassifier, normalize
from ..environment.corpus import N_ACTS, N_TALK, PCA_DIM, Corpus
from ..generator.model import THIRD_PARTY

TRAINED_RUN = ROOT / "checkpoints" / "train" / "arena_s42"
MAX_TURNS = 20
CRISIS = re.compile(r"\b(suicid\w*|kill (my|him|her)self|end (my|it all)|take my (own )?life|self[- ]?harm|hurt myself|"
                    r"cut myself|overdos\w*|don'?t want to (live|be alive)|matarme|suicidarme|quitarme la vida|"
                    r"hacerme daño)\b", re.IGNORECASE)
HELP = ("**This demo has stopped.** It looks like you may be going through something serious. This is a research "
        "prototype, not a counsellor. Please talk to someone now:\n\n"
        "- Colombia: **Línea 192, opción 4** (Ministerio de Salud) · Bogotá: **Línea 106** · Emergencies: **123**\n"
        "- Elsewhere: your local emergency number or a crisis line.")
DISCLAIMER = ("**LUMA demo — research prototype (Machine Learning 2026-III, Universidad Distrital).** You play a client "
              "talking about a behaviour change (drinking, smoking, exercise…). A reinforcement-learning agent chooses the "
              "therapist's next move; a small language model fine-tuned on AnnoMI writes the sentence (or a real AnnoMI "
              "sentence is retrieved). It can make mistakes and it is **not therapy**. English only. "
              "Nothing leaves this computer.")


class DemoEngine:
    def __init__(self):
        torch.set_num_threads(4)
        self.c = Corpus()
        self.tok = AutoTokenizer.from_pretrained(BASE)
        self.base = AutoModel.from_pretrained(BASE).eval()
        ck = torch.load(DEFAULT_EVALUATOR, map_location="cpu", weights_only=False)
        self.clf = TalkTypeClassifier(AutoModel.from_config(AutoConfig.from_pretrained(BASE)))
        self.clf.load_state_dict(ck["state_dict"])
        self.clf.eval()
        self.head_w = torch.from_numpy(self.c.eval_head_w)
        self.head_b = torch.from_numpy(self.c.eval_head_b)
        ev_path = TRAINED_RUN / "evaluator_final.pt"
        if ev_path.exists():   # the evaluator agent's adapted head
            sd = torch.load(ev_path, map_location="cpu")["head"]
            self.head_w, self.head_b = sd["weight"], sd["bias"]
        enc = StateEncoder(True)
        th_path = TRAINED_RUN / "therapist_best.pt"
        if th_path.exists():
            self.therapist = DQNTherapist(enc)
            self.therapist.load_state_dict(torch.load(th_path, map_location="cpu"))
            self.therapist.training = False
            self.therapist_name = f"DQN agent ({TRAINED_RUN.name}, best validation checkpoint)"
        else:
            self.therapist = HeuristicMITherapist()
            self.therapist_name = "heuristic MI baseline (no trained run found)"
        self.t_rows = np.flatnonzero(self.c.utt.interlocutor.eq("therapist").to_numpy() & (self.c.act_id >= 0))
        try:   # W2 transformer that writes the therapist's sentence for the chosen act
            from ..generator.model import TherapistGenerator
            self.generator = TherapistGenerator(device="cpu", threads=4)
        except Exception as err:   # no model available: the demo falls back to retrieval
            print(f"generator not available ({err}); replies will be retrieved")
            self.generator = None
        self.topics = ["any"] + sorted(set(self.c.topics_of("train")))

    # -------------------------------------------------------------- perception
    @torch.no_grad()
    def perceive(self, text: str):
        enc = self.tok([normalize(text)], truncation=True, max_length=128, return_tensors="pt")
        h = self.base(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        emb = ((h * m).sum(1) / m.sum(1)).numpy()
        feats = self.clf.encoder(**enc).last_hidden_state[:, 0]
        probs = torch.softmax(feats @ self.head_w.T + self.head_b, -1).numpy()[0]
        pca = (self.c.pca.transform(emb) / np.sqrt(self.c.pca.explained_variance_[:1])).astype(np.float32)[0]
        unit = emb[0] / np.linalg.norm(emb[0])
        return probs, pca, unit

    @torch.no_grad()
    def sentence_pca(self, text: str) -> np.ndarray:
        """PCA vector of a sentence, as the dialogue state stores it (used for generated therapist sentences)."""
        enc = self.tok([normalize(text)], truncation=True, max_length=128, return_tensors="pt")
        h = self.base(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        emb = ((h * m).sum(1) / m.sum(1)).numpy()
        return (self.c.pca.transform(emb) / np.sqrt(self.c.pca.explained_variance_[:1])).astype(np.float32)[0]

    # -------------------------------------------------------------- dialogue state (same layout as corpus.raw_state)
    def state(self, s: dict) -> np.ndarray:
        zero = np.zeros(PCA_DIM, dtype=np.float32)
        hist = s["act_counts"] / max(1.0, s["act_counts"].sum())
        la = np.zeros(N_ACTS, dtype=np.float32)
        if s["last_act"] is not None:
            la[s["last_act"]] = 1
        p = s["last_probs"] if s["last_probs"] is not None else np.zeros(N_TALK, dtype=np.float32)
        tc = s["talk_counts"]
        th = tc / max(1.0, tc.sum())
        ratio = tc[2] / max(1.0, tc[2] + tc[0])
        tail = np.array([ratio, s["turn"] / MAX_TURNS, float(s["last_c"] is None)], dtype=np.float32)
        return np.concatenate([s["last_t"] if s["last_t"] is not None else zero,
                               s["last_c"] if s["last_c"] is not None else zero, hist, la, p, th, tail]).astype(np.float32)

    def choose_act(self, s: dict) -> int:
        class _Env:   # the agent only reads the turn and horizon from the environment
            turn = min(s["turn"], MAX_TURNS - 1)
            last_perceived = s["last_probs"]
            class cfg:
                max_turns = MAX_TURNS
        return int(self.therapist.act(self.state(s), _Env()))

    def realise(self, act: int, topic: str, query_unit, used: set) -> int:
        rows = self.t_rows[(self.c.act_id[self.t_rows] == act) & ~np.isin(self.t_rows, list(used))]
        if topic != "any" and (self.c.topics[rows] == topic).sum() >= 3:
            rows = rows[self.c.topics[rows] == topic]
        if query_unit is None:
            return int(np.random.default_rng().choice(rows))
        return int(rows[np.argmax(self.c.prev_unit[rows] @ query_unit)])


ENGINE: DemoEngine | None = None
ARENA = None   # arena_view.ArenaView, the "Watch the agents" tab


def new_state(topic: str) -> dict:
    return {"topic": topic, "turn": 0, "act_counts": np.zeros(N_ACTS, dtype=np.float32),
            "talk_counts": np.zeros(N_TALK, dtype=np.float32), "last_t": None, "last_c": None, "last_act": None,
            "last_probs": None, "used": set(), "trace": [], "stopped": False, "history": [], "mode": "generated"}


def therapist_turn(s: dict, query_unit=None) -> str:
    """The DQN chooses the act; the transformer writes the sentence (or the environment retrieves a real one)."""
    e = ENGINE
    act = e.choose_act(s)
    if not s["history"] and s.get("mode") == "generated":
        act = ACTS.index("open_question")   # nothing to reflect yet: the session opens with an open question
    text, how = None, "retrieved from AnnoMI"
    if s.get("mode") == "generated" and e.generator is not None:
        topic = s["topic"] if s["topic"] != "any" else "a behaviour change the client is considering"
        text = e.generator.generate(ACTS[act], topic, s["history"])
        if not text or CRISIS.search(text) or THIRD_PARTY.search(text):   # unusable output: use a real sentence
            text = None
        else:
            how, s["last_t"] = f"generated ({e.generator.name})", e.sentence_pca(text)
    if text is None:
        row = e.realise(act, s["topic"], query_unit, s["used"])
        s["used"].add(row)
        text, s["last_t"] = e.c.utt.text[row], e.c.pca_emb[row]
    s["act_counts"][act] += 1
    s["last_act"] = act
    s["acts"] = s.get("acts", []) + [ACTS[act]]
    s["history"].append(("therapist", text))
    return f"**[{ACTS[act].replace('_', ' ')}]** {text}\n\n<sub>{how}</sub>"


def start(topic, mode):
    s = new_state(topic)
    s["mode"] = "generated" if mode.startswith("Generated") else "retrieved"
    opening = therapist_turn(s)
    return [{"role": "assistant", "content": opening}], s, panel(s), plot(s)


def panel(s: dict) -> str:
    if not s["trace"]:
        return f"Therapist: {ENGINE.therapist_name}\n\nWrite your first reply as the client."
    last = s["trace"][-1]
    probs = " · ".join(f"{t} {p:.2f}" for t, p in zip(TALK_TYPES, last["probs"]))
    tc = s["talk_counts"]
    ratio = tc[2] / max(1e-6, tc[2] + tc[0])
    acts = ", ".join(a.replace("_", " ") for a in s.get("acts", [])[-6:])
    return (f"**Your last message:** {last['label']} talk ({probs})\n\n"
            f"**Session change-talk ratio (perceived):** {ratio:.2f} after {s['turn']} turns\n\n"
            f"**Therapist acts so far:** {acts}\n\nTherapist: {ENGINE.therapist_name}")


def plot(s: dict):
    import pandas as pd
    rows = [{"turn": i + 1, "score": t["probs"][2] - t["probs"][0]} for i, t in enumerate(s["trace"])]
    return pd.DataFrame(rows or [{"turn": 0, "score": 0.0}])


def respond(message, history, s):
    if not message.strip() or s is None or s["stopped"]:
        return history, s, gr.update(), gr.update(), ""
    history = history + [{"role": "user", "content": message}]
    if CRISIS.search(message):
        s["stopped"] = True
        history.append({"role": "assistant", "content": HELP})
        return history, s, panel(s) + "\n\n**Session stopped by the safety layer.**", plot(s), ""
    s["history"].append(("client", message))
    probs, pca, unit = ENGINE.perceive(message)
    label = TALK_TYPES[int(probs.argmax())]
    s["trace"].append({"text": message, "probs": probs, "label": label})
    s["talk_counts"] += probs
    s["last_probs"], s["last_c"] = probs, pca
    s["turn"] += 1
    if s["turn"] >= MAX_TURNS:
        history.append({"role": "assistant", "content": "Our time is up for today. Thank you for talking with me."})
    else:
        history.append({"role": "assistant", "content": therapist_turn(s, unit)})
    return history, s, panel(s), plot(s), ""


def build() -> gr.Blocks:
    from .arena_view import CLIENTS, EVALUATORS, SPLITS, THERAPISTS
    with gr.Blocks(title="LUMA demo") as demo:
        gr.Markdown(DISCLAIMER)
        with gr.Tab("Watch the agents"):
            gr.Markdown("A simulated session between **agents only**, as in training and evaluation. Every sentence is a "
                        "real AnnoMI utterance, so each client turn shows its **expert label** next to what the "
                        "**evaluator** perceived.")
            with gr.Row():
                a_t = gr.Dropdown(THERAPISTS, value=THERAPISTS[0], label="Therapist")
                a_c = gr.Dropdown(CLIENTS, value=CLIENTS[1], label="Client")
                a_e = gr.Dropdown(EVALUATORS, value=EVALUATORS[0], label="Evaluator")
            with gr.Row():
                first_split = list(SPLITS)[0]
                a_split = gr.Dropdown(list(SPLITS), value=first_split, label="Session pool")
                a_topic = gr.Dropdown(ARENA.topics(first_split), value="random", label="Topic")
                a_m0 = gr.Slider(0.05, 0.9, value=0.3, step=0.05, label="Client's starting motivation m0")
                a_seed = gr.Number(value=7, precision=0, label="Random seed")
                a_delay = gr.Slider(0, 2, value=0.8, step=0.1, label="Seconds between turns")
            play = gr.Button("Play a session", variant="primary")
            with gr.Row():
                with gr.Column(scale=3):
                    a_transcript = gr.Markdown()
                with gr.Column(scale=2):
                    a_summary = gr.Markdown()
                    a_plot = gr.LinePlot(x="turn", y="value", color="series", y_lim=[0, 1], height=300,
                                         title="Hidden motivation of the client (only the environment sees it)")
            a_split.change(lambda sp: gr.update(choices=ARENA.topics(sp), value="random"), [a_split], [a_topic])
            play.click(ARENA.play, [a_t, a_c, a_e, a_split, a_topic, a_m0, a_seed, a_delay],
                       [a_transcript, a_summary, a_plot])
        with gr.Tab("Talk to the therapist"):
            state = gr.State(None)
            with gr.Row():
                with gr.Column(scale=3):
                    topic = gr.Dropdown(ENGINE.topics, value="smoking cessation" if "smoking cessation" in ENGINE.topics else "any",
                                        label="Session topic")
                    mode = gr.Radio(["Generated by the transformer (W2)", "Retrieved real AnnoMI sentence"],
                                    value="Generated by the transformer (W2)", label="Therapist sentences")
                    begin = gr.Button("Start a new session", variant="primary")
                    chat = gr.Chatbot(height=480, label="Session")
                    box = gr.Textbox(placeholder="Type your reply as the client and press Enter", label="You (client)")
                with gr.Column(scale=2):
                    info = gr.Markdown("Press **Start a new session**.")
                    score = gr.LinePlot(x="turn", y="score", y_lim=[-1, 1], title="Your talk, turn by turn: change (+1) vs sustain (−1)",
                                        height=300)
            begin.click(start, [topic, mode], [chat, state, info, score])
            box.submit(respond, [box, chat, state], [chat, state, info, score, box])
    return demo


def main() -> None:
    global ENGINE, ARENA
    from .arena_view import ArenaView
    ENGINE = DemoEngine()
    ARENA = ArenaView(ENGINE.c)
    build().launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
