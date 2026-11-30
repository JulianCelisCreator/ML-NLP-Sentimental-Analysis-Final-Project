# MI-Arena: a multi-agent learning system for motivational-interviewing dialogue

**System Design Document — Final Project, Team 4 (Machine Learning 2026-III, Universidad Distrital)**
Xiomara Salome Arias Arias · Julian David Celis Giraldo · Alejandro Gomez Moyano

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

Workshop 6 built a classifier for exactly this signal: RoBERTa, macro-F1 0.595, against 0.719 for human experts.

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

**Observation.** The 89-d raw dialogue state, compressed by the W4 autoencoder to **16 dimensions**, plus the turn
fraction. The raw state holds:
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

**Learning.** Double DQN with experience replay and a target network. This is our W3 implementation, extended to the larger
state, with ε-greedy exploration.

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

**Realism constraint (W5).** A GAN-style discriminator is trained to tell real AnnoMI client turns from simulated ones,
using the (therapist act, client talk type, utterance embedding) triples of the previous turns. Its log-probability of
"real" is added to every client's reward, in the spirit of adversarial imitation learning. This keeps both personas
human-like and stops degenerate strategies such as always answering "Mm-hmm".

**Learning.** PPO with a shared actor-critic MLP over the persona-conditioned observation.

### 3.3 Evaluator agent (supervisor)

**Perception.** The **Workshop 6 talk-type classifier**, RoBERTa fine-tuned on AnnoMI. Its 768-d features and probabilities
are pre-computed for every utterance in the pools.

**Learning.**
1. An adaptive head over those features is updated online on the episodes in which the environment reveals the true labels
   of a 10% audit sample. This mirrors a supervisor double-coding a fraction of sessions.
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

**Clients:** a **replay client** that answers with the empirical talk-type distribution observed after each therapist act
in AnnoMI.

**Evaluator:** the frozen W6 classifier with no adaptation.

## 4. Integration of the six workshops

| Workshop | Technique | Role in MI-Arena |
|---|---|---|
| **W1** Baselines | logistic regression, rule-based policies | scripted and behaviour-cloned therapists; a replay client; a TF-IDF evaluator baseline |
| **W2** Deep learning | RoBERTa (transformer) | utterance embeddings; the client-dynamics model (talk-type prediction from context and act); the evaluator's perception |
| **W3** Reinforcement learning | DQN (W3), PPO, contextual bandit | therapist policy, client policy and evaluator review policy |
| **W4** Autoencoders | dialogue-state autoencoder | compresses the last turns and act history into the 64-d state shared by therapist and client |
| **W5** GANs | conditional generator + discriminator | realism discriminator for the client (adversarial imitation); conditional generator of client personas `z` for diverse training scenarios |
| **W6** Medical domain | AnnoMI talk-type classifier, MITI fidelity indices, clinical safety rules | evaluator perception, therapist reward shaping, domain validation of learned behaviour, safety layer of the interactive demo |

## 5. Training protocol

The training runs in phases. Phase 1 is the warm-up:
- pre-compute embeddings;
- train the W4 dialogue-state autoencoder on AnnoMI sessions;
- fit the client-dynamics model;
- train the realism discriminator on real sessions.

| Phase | What learns | Opponents |
|---|---|---|
| 2. Therapist vs fixed clients | therapist | replay client, then frozen cooperative and adversarial clients |
| 3. Co-training | therapist + client (alternating updates) | each other |
| 4. Arms race | evaluator head and review policy | the adversarial client trained in phase 3 |
| 5. Population play | all three | a pool of past checkpoints (fictitious self-play), to reduce non-stationarity |

**Reproducibility.**
- 3 seeds per configuration.
- All hyperparameters live in versioned config files.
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

**Ablations.** No RL (heuristic), no W4 autoencoder (raw embeddings), no GAN realism reward, no evaluator adaptation, and a
W6 evaluator replaced by TF-IDF.

**Robustness and generalisation.** Unseen topics (test pools), unseen adversarial personas, more clients per therapist
(scalability), and noisy transcripts.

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
- The therapist policy chooses an act, and a retrieved therapist utterance adapted with templates is shown.
- A side panel plots the motivation trajectory and shows the chosen acts and the words the evaluator relied on (Integrated
  Gradients from W6).

The demo runs fully on the local machine with no external API. It shows a research-prototype disclaimer, and a **safety
layer** stops the session and displays crisis-line information when risk phrases appear. It works in English, the language
of AnnoMI.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Non-stationary multi-agent learning | target networks, replay, alternating updates, checkpoint pools |
| Degenerate client (always "Mm-hmm") | realism discriminator reward and per-persona entropy bonus |
| Small corpus (133 sessions) | retrieval from real utterances instead of generation; GAN personas for scenario diversity |
| Evaluator errors driving the therapist | true labels kept for evaluation; audit sample for evaluator adaptation; the perceived-vs-true gap reported |
| Compute | everything after phase 1 runs on cached embeddings (vectors, not text), so RL is cheap; transformers are only used once and in the demo |

## References (design document)

- Magill, M., et al. (2018). A meta-analysis of motivational interviewing process. *J. Consult. Clin. Psychol.*, 86(2), 140–157.
- Miller, W. R., & Rollnick, S. (2013). *Motivational Interviewing: Helping People Change* (3rd ed.). Guilford.
- Moyers, T. B., et al. (2016). The MITI 4. *J. Subst. Abuse Treat.*, 65, 36–42.
- Wu, Z., et al. (2022). Anno-MI: a dataset of expert-annotated counselling dialogues. *ICASSP 2022*.
- Wu, Z., et al. (2023). Creation, analysis and evaluation of AnnoMI. *Future Internet*, 15(3), 110.
- Further references (MARL, GAIL, PPO, DQN, fictitious play, reward hacking) are collected for the final report.
