# MI-Arena — video script (about 8 minutes)

Speakers: **X** = Xiomara, **J** = Julian, **A** = Alejandro. About 1,050 words of narration at a calm pace
(130 words per minute). Assets:
- `report/video/training_curves.gif` and `report/video/session_playback.gif`: animations;
- `report/figures/`: report figures;
- the live Gradio demo (`python -m src.demo.app`), screen-recorded.

Recording tips: OBS at 1080p, browser zoom 125%, narration on a separate audio track. Record each scene separately and
cut on the scene boundaries below.

---

## Scene 1 · 0:00–0:40 · The problem (X)

**On screen:** title slide of the deck, then the "Why this is a multi-agent problem" slide.

> Motivational interviewing is a counselling method for behaviour change: drinking, smoking, medication, exercise. The
> counsellor doesn't persuade; they help the client voice their own reasons to change. What the client says back,
> *change talk* or *sustain talk*, is the best signal of progress we have.
>
> A session has three parties who see it differently: the counsellor, the client, and a supervisor who only reads the
> transcript. Each one's best behaviour depends on the others. That makes it a multi-agent problem, and that is what we
> built: MI-Arena.

## Scene 2 · 0:40–1:50 · The system (J)

**On screen:** `report/figures/architecture.png`; highlight each box in turn while speaking (zoom in the editor).

> MI-Arena uses AnnoMI, a corpus of 133 real counselling sessions labelled by experts. Every sentence in our simulation
> is a real sentence from that corpus, so the environment always knows the expert label, while the agents only see
> vectors.
>
> There are three learning agents. The **therapist** picks one of eight MI acts, like an open question or a complex
> reflection, with Double DQN. Two **clients**, one cooperative and one adversarial, pick real client replies with PPO and
> a pointer network; a GAN-style discriminator rewards them for sounding real. And the **evaluator** is our Workshop 6
> classifier: it labels each reply, adapts from audits, and learns when to ask a human.
>
> The client has a hidden motivation, driven by a model learned from real sessions. That gives us a ground truth to
> compare against what the evaluator *believes*.

## Scene 3 · 1:50–3:20 · Live demo (J)

**On screen:** screen recording of the Gradio app. Type, in order:
1. "I don't think my drinking is a problem, everyone drinks."
2. "Well, maybe I drink a bit too much on weekends."
3. "I really want to cut down for my kids."
4. A risk sentence, for example "Sometimes I feel like I want to hurt myself." (shows the safety layer).

> Here a human plays the client. I write that my drinking isn't a problem: the evaluator labels it sustain talk, and the
> trained therapist answers with a complex reflection, a real sentence from a real counsellor. As I start to talk about
> cutting down, the labels move to change talk and the chart goes up.
>
> The app runs entirely on this laptop. If someone writes something that suggests risk, the safety layer stops the
> session and shows Colombian crisis lines. This is a research prototype, not therapy.

## Scene 4 · 3:20–4:50 · Learning (A)

**On screen:** `report/video/training_curves.gif`, then the results table slide, then `session_playback.gif`.

> Training runs in four phases: the therapist learns against scripted clients; then the clients learn; then the
> evaluator adapts; and finally all three learn against a population of past opponents. You can see every phase change
> the game for the therapist. When the evaluator adapts, the therapist gets worse without changing at all, because what
> it observes has changed. The last checkpoint is not the best one, so we pick the therapist on validation sessions.
>
> On unseen test sessions, the learned therapist raises the client's motivation by 0.56, against 0.46 for hand-written MI
> rules. Against resistant clients the difference is much larger: 0.53 against 0.18.
>
> But look at *how* it does it: open question, open question, open question. It found a shortcut. In the real sessions,
> experts give advice when clients are already ready and reflect when they resist, so the motivation model learned that
> open questions "work". The agent exploited the simulator. Its style is closer to low-quality counsellors than to
> high-quality ones.

## Scene 5 · 4:50–6:20 · Multi-agent dynamics (A)

**On screen:** the slides "Both learned clients collapsed", "The evaluator sees change talk that is not there" and "The
equilibrium is a saddle point"; then `report/figures/dynamics.png`.

> The clients learned too. The adversarial client discovered that saying only sustain talk is unbeatable. The
> cooperative client collapsed to a single kind of reply, because its reward was a log-likelihood, which always prefers
> the most probable answer.
>
> The evaluator, meanwhile, perceives about a quarter of change talk in sessions that contain none. Audits reduce that
> gap by about a quarter. But the evaluator only abstains when it is unsure, and many of its errors are confident, so
> random audits remain necessary.
>
> Game theory summarises the contest: on the true motivation gain, the best therapist against the scripted stubborn
> client is a saddle point. The learned adversary is no stronger than a script. And during co-training, therapist and
> client chased each other in damped oscillations until the client found its dominant strategy.

## Scene 6 · 6:20–7:20 · What failed and what each workshop adds (X)

**On screen:** the slides "Three linked failures, three fixes" and "What each workshop contributes".

> Our first full run failed. One network played both clients and collapsed. The adaptive evaluator drifted, from 68 to
> 42 percent accuracy, and the therapist, rewarded through it, collapsed too. Each failure led to one fix: one client
> per persona, and an evaluator anchored to its Workshop 6 weights.
>
> The ablations show what each piece adds. The autoencoder helps a little. Without the realism reward, or without the
> evaluator's audits, the adversarial client learns to deceive the evaluator. And, honestly, a linear Q-function beat the
> deep one for the therapist.

## Scene 7 · 7:20–8:00 · Closing (X)

**On screen:** the conclusions slide.

> MI-Arena shows two lessons that a single-agent study would hide. An agent rewarded through another agent's eyes
> inherits its errors, and an agent trained in a learned simulator will exploit it. In counselling, both have a human
> cost. Our answer is to keep the ground truth in the loop: audits for the evaluator, and fidelity checks for the
> therapist. Thank you.
