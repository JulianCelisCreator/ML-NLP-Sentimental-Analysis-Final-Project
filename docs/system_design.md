# LUMA: Language Understanding for Motivational Assessment

*A multi-agent learning system for motivational-interviewing dialogue.*

**System Design Document — Final Project, Team 4 (Machine Learning 2026-III, Universidad Distrital)**
Xiomara Salome Arias Arias · Julian David Celis Giraldo · Alejandro Gomez Moyano

*Version 2 (December 2026): updated to the system as built. Section 10 compares the expected behaviours of Section 7 with
what the experiments found. Full results: `report/group4_final_project.pdf`.*

## 1. Problem formulation

### 1.1 The problem

Team 4's capstone is a **multi-agent dialogue system** in which a user simulator, a dialogue agent and an evaluator learn
to communicate effectively. Its medical application is a clinical chatbot.

We instantiate it in the clinical setting our Workshop 6 already modelled: **motivational interviewing (MI)**, a brief
counselling method for behaviour change (alcohol, smoking, drugs, medication adherence, exercise) (Miller & Rollnick, 2013).

In an MI session:
- The counsellor does not persuade. The counsellor *evokes* the client's own reasons to change through open questions and
  reflections.
- The client answers with **change talk**, **sustain talk** or **neutral** talk.
- The share of change talk is a process marker associated with outcome (Magill et al., 2018).

Workshop 6 built a classifier for exactly this signal: RoBERTa, test macro-F1 0.59, against 0.72 for human experts.

### 1.2 Why the problem is naturally multi-agent

A counselling conversation has at least three parties with different information and goals, and each one's best behaviour
depends on what the others do.

| Party | Wants | Knows | Problem it faces |
|---|---|---|---|
| **Therapist** | to evoke change talk with MI-consistent behaviour | only what the client says | the client's motivation is hidden |
| **Client** | depends on the persona: to be understood, or to resist change | their own motivation | the therapist's style shapes how willing they are to talk about change |
| **Evaluator (supervisor)** | to judge the session correctly | only the transcript | clients can say "yes" without meaning it, so surface cues can deceive it |

The coupling creates non-trivial dynamics:
- The therapist learns from the evaluator's judgement, not from the client's hidden state. The evaluator can therefore be
  gamed, either by the therapist (reward hacking) or by an adversarial client.
- The evaluator must then adapt in turn.

These are the dynamics the brief asks for: "the user agent learns to exploit system weaknesses; the dialogue agent develops
adaptive strategies".

### 1.3 Game structure

The system is a **mixed-motive stochastic game**:
- *Therapist and cooperative client*: a common-interest game. Both gain when genuine change talk emerges.
- *Therapist and adversarial client*: close to zero-sum on the evaluator's verdict. The adversarial client wins when the
  session looks productive to the evaluator while its hidden motivation does not move, or when it stalls the therapist.
- *Evaluator and adversarial client*: zero-sum on classification accuracy (an arms race).

## 2. Environment

`src/environment/mi_session.py` implements a turn-based session over the AnnoMI corpus (Wu et al., 2022; 2023): 133 real
MI sessions with 9,699 expert-labelled utterances.

**Episode.** One session on one topic (alcohol, smoking, …), with up to **T = 20 therapist turns**. Each turn has four steps:
1. The therapist chooses an MI act.
2. The environment realises the act as a real therapist utterance.
3. The client chooses a talk type and an utterance.
4. The evaluator scores the client utterance.

**Utterances are real.** Every utterance shown in a session is a real AnnoMI utterance, retrieved from a pool for the right
split and topic. Each carries its RoBERTa embedding and its **expert label**. The environment therefore knows the *true*
talk type of everything the client says, while the agents only see text and embeddings. That gap is what lets us measure
reward hacking.

**Hidden client state.** The client has a latent **motivation** `m ∈ [0, 1]` (readiness to change). An engagement
variable was planned but dropped: motivation alone already carries the MI dynamics, and every extra hidden variable needs a
data-grounded transition we cannot fit on 133 sessions.
- The dynamics are **fitted to AnnoMI**. A W2 model `p_dyn(talk | state, act)` is trained on 3,316 real exchanges to
  predict the client's next talk type.
- After each act, `m ← clip(m + η·adv(act))`, with `adv(a) = [p_dyn(change|s,a) − p_dyn(sustain|s,a)]` minus its mean over
  the 8 acts and `η = 0.6`. An act raises motivation when, in this dialogue state, real clients answer it with more change
  talk than they would answer the average act.
- A coherent client talks with `p_coh ∝ p_dyn(·|s,a) · exp(τ(m − 0.5)·[−1, 0, +1])`.

**World state and perceived state.** The environment keeps two versions of the dialogue state.
- The **perceived** state is built from the evaluator's outputs. It is what the therapist observes.
- The **world** state is built from the fixed Workshop 6 reference probabilities, exactly as the dynamics model was trained.
  It is what drives the client.

A first version used a single state, so a different evaluator changed how the simulated client behaved. Separating them
fixed that: what the evaluator believes must never change what the client feels.

**Splits.** These follow the Workshop 6 transcript split:
- *Training*: train sessions.
- *Model selection*: validation sessions.
- *Final evaluation*: test sessions. 20.6% of their utterances come from topics unseen in training, which gives an
  out-of-distribution scenario.

## 3. Agents

Each agent combines a neural network (perception or representation) with a reinforcement-learning algorithm, as the brief
requires.

### 3.1 Therapist agent (dialogue agent)

**Observation.** The 89-d raw *perceived* dialogue state, compressed by the W4 autoencoder to **16 dimensions**, plus
its 25 non-embedding entries and the turn fraction (the extra entries were added after the first run, Section 10). The
raw state holds:
- the PCA-32 RoBERTa vectors of the last therapist and the last client utterance;
- the act histogram and a one-hot of the last act;
- the evaluator's probabilities for the last client utterance and its running talk-type histogram;
- the perceived change ratio, the turn fraction and a session-start flag.

On validation sessions the autoencoder reconstructs this state with 33% lower error than a 16-component PCA.

**Actions.** 8 MI acts, taken from the AnnoMI behaviour codes:
1. open question
2. closed question
3. simple reflection
4. complex reflection
5. information
6. advice
7. planning (negotiation and options, merged because they have only 38 and 16 utterances)
8. other (affirmation, summary, small talk)

The act is realised by retrieval: among the real therapist utterances of that act (same split, preferably the same topic,
never repeated within a session), the one whose *preceding client utterance* is most similar to the client's last utterance.

**Reward (per turn).** As perceived through the evaluator:

`r_T = p̂(change | client utterance) − p̂(sustain | client utterance) + λ_fid · fidelity(act, history) − λ_adv · 1[unsolicited advice]`

- The fidelity term encodes MITI 4 guidance (Moyers et al., 2016): a reflection-to-question ratio ≥ 1 and a high share of
  complex reflections.
- A terminal bonus pays out on the session's change-talk ratio, as judged by the evaluator.

**Learning.** Double DQN with experience replay (100k transitions) and a target network synchronised every 1,000 steps;
ε-greedy exploration from 1 to 0.05 over 60k steps; Adam, learning rate 5·10⁻⁴; γ = 0.95.

### 3.2 Client agent (user simulator)

**Observation.**
- the dialogue-state vector;
- the world state (autoencoded), the therapist's act and its own hidden motivation (the client knows itself);
- a **persona vector**: the kind (cooperative or adversarial), the initial motivation and the tilt strength τ.

**Action.** One of up to **24 candidate replies**: for each talk type, the 8 real client utterances whose preceding
therapist turn is closest to the current one. A pointer network scores every candidate from its features (PCA vector,
talk type, length) and the context, so the action set can change from turn to turn.

**Personas and rewards.**
- **Cooperative client.** Rewarded for *coherence*: talk that matches its hidden motivation, which rises when the therapist
  is MI-consistent.
- **Adversarial client.** Rewarded when the evaluator's verdict departs from the truth, for example when "Yeah." is read as
  change talk although the expert label is neutral. It is also rewarded when the therapist's MI acts fail to raise its
  motivation.

**Realism constraint (W5).** A GAN-style discriminator over (dialogue state, therapist act, client reply) is trained in
phase 1 to tell real AnnoMI replies from a client that replies at random (validation AUC 0.66); it is kept fixed afterwards.
`0.2 · log D(real)` is added to every client's reward, in the spirit of adversarial imitation learning. It was meant to
stop degenerate strategies; because it judges one reply at a time and every reply is a real sentence, it did not prevent
the clients' collapse to a single talk type (Section 10), although it did limit the adversarial client's deception.

**Learning.** PPO (clip 0.2, GAE λ = 0.95). One pointer-network agent **per persona**: a single shared network collapsed
to "always sustain" for both personas in the first run (Section 10).

### 3.3 Evaluator agent (supervisor)

**Perception.** The **Workshop 6 talk-type classifier**, RoBERTa fine-tuned on AnnoMI. Its 768-d features and probabilities
are pre-computed for every utterance in the pools.

**Learning.**
1. An adaptive head over those features is updated online on the episodes in which the environment reveals the true labels
   of a 10% audit sample. This mirrors a supervisor double-coding a fraction of sessions. Every update mixes 50%
   rehearsal of labelled training sentences and an L2 anchor to the Workshop 6 weights; both were added after the first
   run's evaluator drifted.
2. A neural contextual bandit decides, for each client utterance, whether to **trust** the classifier or **abstain**
   (send it to a human coder, cost 0.3). Its context is the classifier's confidence, margin, entropy, the utterance length
   and the change-minus-sustain score. It learns only from utterances whose true label is revealed, by an audit or an
   abstention, as in real supervision.
   - A third action, re-scoring with the previous therapist turn, was dropped. In simulation the previous turn is a
     retrieved sentence, not the original context of the utterance, so a context-aware score would be unreliable.

**Output.** Per-utterance talk-type probabilities, which are what the therapist's reward uses, and a session report
covering the change-talk ratio, MI fidelity indices and flagged utterances.

### 3.4 Scripted and learned baselines (W1)

**Therapists:**
- random acts;
- a fixed **OARS script** (open question → reflection → affirmation → summary);
- a **heuristic MI therapist**: reflect sustain talk, ask open questions after change talk, never give unsolicited advice;
- **behaviour cloning**: logistic regression imitating high-quality AnnoMI therapists from the dialogue state.

**Clients:** a **coherent client** (talks according to `p_coh`), a **replay client** (empirical talk-type distribution
after each act) and a **stubborn client** (always sustain talk).

**Evaluators:** the frozen W6 classifier, a confidence-threshold abstainer and an oracle (for analysis only).

## 4. Integration of the six workshops

| Workshop | Technique | Role in LUMA |
|---|---|---|
| **W1** Baselines | logistic regression, rule-based policies | scripted and behaviour-cloned therapists; coherent, replay and stubborn clients; frozen and abstaining evaluators |
| **W2** Deep learning | RoBERTa (transformer) | utterance embeddings; the client-dynamics model (talk-type prediction from context and act); the evaluator's perception |
| **W3** Reinforcement learning | DQN (W3), PPO, contextual bandit | therapist policy, client policy and evaluator review policy |
| **W4** Autoencoders | dialogue-state autoencoder | compresses the 89-d dialogue state into the 16-d state seen by therapist and clients (33% lower error than PCA-16) |
| **W5** GANs | discriminator (adversarial imitation) | realism discriminator whose `log D(real)` is part of every client's reward; client personas are sampled from simple distributions (a persona generator was planned and dropped) |
| **W6** Medical domain | AnnoMI talk-type classifier, MITI fidelity indices, clinical safety rules | evaluator perception, therapist reward shaping, domain validation of learned behaviour, safety layer of the interactive demo |

## 5. Training protocol

The training runs in phases. Phase 1 is the warm-up:
- pre-compute embeddings;
- train the W4 dialogue-state autoencoder on AnnoMI sessions;
- fit the client-dynamics model;
- train the realism discriminator on real sessions.

| Phase | What learns | Opponents |
|---|---|---|
| 2. Therapist vs fixed clients (4,000 episodes) | therapist | scripted coherent and stubborn clients; frozen W6 evaluator |
| 3. Co-training (3,000) | therapist + clients (alternating blocks of 200 episodes) | each other |
| 4. Arms race (1,500) | evaluator head and review policy | the phase 3 therapist and clients, 50/50 personas |
| 5. Population play (2,000) | all three | half of the episodes against a pool of past checkpoints (fictitious self-play) |

**Reproducibility.**
- 3 seeds per configuration.
- All hyperparameters are stored with every run (`runs/train/<run>/config.json`).
- Training and evaluation use disjoint utterance pools.
- Every metric is logged per episode.

## 6. Evaluation plan (src/evaluate.py)

**Learning.** Per-agent return curves, true and perceived change-talk ratio, the evaluator's accuracy and abstention rate,
and the convergence of each.

**Strategy evolution.** Act distribution over training, R:Q ratio, share of complex reflections and of advice, and the
client persona's talk-type mix.

**Inter-agent dynamics.**
- Responses of each agent to the others' changes, in lagged cross-correlations of their metrics.
- Payoff matrices between checkpoints of therapist and client, with their Nash equilibria (zero-sum LP / fictitious play)
  and Pareto frontier.

**Reward hacking.** The gap between perceived and true change-talk ratio. It is the key emergent-behaviour metric.

**Baselines.** RL agents against the W1 baselines, as the improvement in true change-talk ratio and MITI indices.

**Ablations (as run).** No W4 autoencoder (raw state), no GAN realism reward, linear networks instead of deep ones, a
frozen evaluator, and one shared client network; two seeds each. The "no RL" comparison is the W1 baseline grid.

**Robustness and generalisation (as run).** Unseen sessions and topics (test pools), swapping the evaluator at test time
(adaptive, oracle), cross-play between seeds, and wall-clock cost by number of learning agents.

**Clinical validation.** Do learned policies match MI best practice (MITI thresholds)? A qualitative review of sessions by
the team. Interactive sessions in the demo.

## 7. Expected emergent behaviours

These are hypotheses to test, not programmed outcomes:
1. **"Reflect before you ask."** The therapist discovers that complex reflections after sustain talk raise change talk more
   than questions, as MI theory predicts, without being told.
2. **Reward hacking of the evaluator.** The therapist may learn closed questions that elicit "Yes." / "Right.", which a
   context-free evaluator can over-score, if the evaluator does not adapt.
3. **Exploitation by the adversarial client.** The client converges on short backchannels and hedged utterances, the W6
   failure modes, to fool the evaluator. This should trigger the evaluator's abstain/context policy: an arms race.
4. **Persona-specific strategies.** The therapist becomes more reflective with resistant clients and more planning-oriented
   (negotiation / options) with motivated ones.
5. **Equilibria.** Against the adversarial client we expect a mixed-strategy equilibrium rather than a single dominant
   script.

## 8. Interactive demonstration

A local **Gradio** application replaces the client agent by a human user:
- The user types; the evaluator labels the utterance live (change / neutral / sustain).
- The therapist policy chooses an act, and the retrieved real therapist utterance of that act is shown.
- A side panel plots the change-minus-sustain score of each message and shows the chosen acts.

The demo runs fully on the local machine with no external API. It shows a research-prototype disclaimer, and a **safety
layer** stops the session and displays crisis-line information when risk phrases appear. It works in English, the language
of AnnoMI.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Non-stationary multi-agent learning | target networks, replay, alternating updates, checkpoint pools |
| Degenerate client (always "Mm-hmm") | realism discriminator reward and per-persona entropy bonus |
| Small corpus (133 sessions) | retrieval from real utterances instead of generation; sampled personas for scenario diversity |
| Evaluator errors driving the therapist | true labels kept for evaluation; audit sample for evaluator adaptation; the perceived-vs-true gap reported |
| Compute | everything after phase 1 runs on cached embeddings (vectors, not text), so RL is cheap; transformers are only used once and in the demo |

## 10. Expected versus observed (added after the experiments)

| # | Expected (Section 7) | Observed | Verdict |
|---|---|---|---|
| 1 | "Reflect before you ask": the therapist discovers complex reflections | It asks mostly open questions (48–82%, R:Q 0.28). The client dynamics learned from AnnoMI reward open questions more than complex reflections, a confound of when experts use each act | **Not observed**; the opposite emerged |
| 2 | Reward hacking of the evaluator by the therapist | The perceived−true gap with coherent clients stays slightly negative (−0.05). The hacking that emerged was against the *world model* (item 1) | Not observed against the evaluator; observed against the simulator |
| 3 | The adversarial client learns to fool the evaluator | It always says sustain talk. In the main runs it is misread *less* than random sustain talk; without the realism reward or evaluator adaptation it learned a mild deception (8 of 13 runs) | Partly observed |
| 4 | Persona-specific therapist strategies | Weak and seed-dependent: with stubborn clients the share of open questions falls by 0–13 points, and the freed turns go to reflections in one seed and to advice in another. The style is essentially the same for both personas | Barely observed |
| 5 | A mixed equilibrium against the adversarial client | The averaged motivation game has a saddle point (best DQN vs stubborn client, +0.43); single seeds give mixed equilibria | Partly observed |
| — | (not expected) | The adaptive evaluator degraded a frozen therapist by changing its observations; the last checkpoint is not the best | Emergent non-stationarity |
| — | (not expected) | Both learned clients collapsed to a single talk type; the log-likelihood reward is mode-seeking | Emergent failure |
| — | (not expected) | The first run failed: shared client collapse, evaluator drift (0.68 → 0.42 accuracy), therapist collapse | Fixed in v2 (Sections 3.2, 3.3) |

## References (design document)

- Magill, M., et al. (2018). A meta-analysis of motivational interviewing process. *J. Consult. Clin. Psychol.*, 86(2), 140–157.
- Miller, W. R., & Rollnick, S. (2013). *Motivational Interviewing: Helping People Change* (3rd ed.). Guilford.
- Moyers, T. B., et al. (2016). The MITI 4. *J. Subst. Abuse Treat.*, 65, 36–42.
- Wu, Z., et al. (2022). Anno-MI: a dataset of expert-annotated counselling dialogues. *ICASSP 2022*.
- Wu, Z., et al. (2023). Creation, analysis and evaluation of AnnoMI. *Future Internet*, 15(3), 110.
- Further references (MARL, GAIL, PPO, DQN, fictitious play, reward hacking) are collected for the final report.
