## 2. Introduction

### 2.1 Motivation

Unhealthy behaviours drive a large share of preventable disease. Among them are excessive drinking, smoking, drug use,
poor medication adherence and inactivity. **Motivational interviewing** (MI) is one of the best-supported brief
counselling methods for changing them (Miller & Rollnick, 2013).

An MI counsellor does not persuade. The counsellor *evokes* the client's own reasons to change, mostly through open
questions and reflections. What the client says in return is the observable signal of progress:
- *change talk*: arguments for changing;
- *sustain talk*: arguments for the status quo;
- *neutral* talk.

Process studies link a higher proportion of change talk to better outcomes (Magill et al., 2018). The behaviour of the
counsellor shapes that proportion (Moyers et al., 2016).

A counselling session is therefore a natural **multi-agent** problem:
- a counsellor acts on a hidden state, the client's motivation;
- a client reacts according to its own disposition, which can be cooperative or resistant;
- a supervisor judges the session from the transcript alone, with all the errors that implies.

Each party's best behaviour depends on the others':
- A counsellor rewarded through a supervisor's judgement can learn to please the supervisor rather than to help the
  client (reward hacking; Skalse et al., 2022).
- A resistant client can exploit the supervisor's blind spots.
- A supervisor that adapts to one population of clients can drift away from another.

### 2.2 What we built

Our team's capstone assignment is a *multi-agent dialogue system* with a user simulator, a dialogue agent and an
evaluator. All three must learn, and the system must integrate the six workshops of the course.

**LUMA** (Language Understanding for Motivational Assessment) instantiates it on the AnnoMI corpus of expert-annotated MI sessions (Wu et al., 2022a; 2023):
1. **A therapist agent** chooses one of eight MI acts per turn with Double DQN (van Hasselt et al., 2016). The act is
   realised as a real AnnoMI therapist sentence by retrieval.
2. **Two client agents**, one cooperative and one adversarial, choose among real AnnoMI client sentences with PPO
   (Schulman et al., 2017). A pointer network scores the candidates (Vinyals et al., 2015). A GAN-style realism
   discriminator keeps them human-like (Goodfellow et al., 2014; Ho & Ermon, 2016).
3. **An evaluator agent** reuses our Workshop 6 talk-type classifier. It adapts its head online from audited sentences
   and learns, as a contextual bandit, when to send a sentence to a human coder.

Every sentence in a simulated session is real, so the environment always knows its **expert label**, while the agents only
see vectors. The system can therefore measure the difference between what the evaluator *perceives* and what is *true*:
the reward-hacking gap, which runs through the whole analysis.

### 2.3 Related work

**Dialogue policy learning and user simulation.** Statistical dialogue managers have long been trained with RL against
user simulators (Levin et al., 2000; Schatzmann et al., 2006). Deep RL extended this to open-ended generation (Li et al.,
2016). Agents that negotiate (Lewis et al., 2017) or play referential games (Lazaridou et al., 2017; Das et al., 2017)
show that strategies emerge from multi-agent training. They also show that learned "languages" drift away from human
language unless something anchors them, which is what our realism discriminator is for.

**Automatic coding of counselling.** MI fidelity has been coded automatically from transcripts for a decade:
- topic models and classifiers (Atkins et al., 2014; Tanana et al., 2016);
- the quality of whole sessions (Pérez-Rosas et al., 2019);
- on AnnoMI, forecasting of therapist actions (Wu et al., 2022b) and transformer and multimodal classifiers of
  client talk type (Wu et al., 2023; Hossain et al., 2024).

These systems are evaluators only. LUMA places such an evaluator *inside* a learning loop, where its errors have
consequences.

**Multi-agent RL.** Markov (stochastic) games formalise several agents acting in a shared environment (Shapley, 1953;
Littman, 1994). Independent learners face non-stationarity: each agent's environment changes as the others learn
(Buşoniu et al., 2008; Hernandez-Leal et al., 2019). Standard remedies include:
- centralised critics (Lowe et al., 2017);
- opponent modelling (Foerster et al., 2018);
- training against populations of past policies, from fictitious play (Brown, 1951; Robinson, 1951; Heinrich et al.,
  2015) to policy-space response oracles and leagues (Lanctot et al., 2017; Vinyals et al., 2019).

Our phase 5 is a simple form of this population play.

## 3. Background

### 3.1 Motivational interviewing and the coding of client language

MI distinguishes the counsellor's *technical* skills (open questions, simple and complex reflections, affirmations,
summaries, with or without permission to give advice) from the client's language. The MITI 4 coding system (Moyers et
al., 2016) rates counsellors with summary indices. Two of them appear in our analysis:
- the **reflection-to-question ratio**, where ≥ 1 is good practice;
- the **share of complex reflections**, where 40–50% or more is good practice.

Client language is coded as change, neutral or sustain talk. In AnnoMI the client distribution is 64.4% neutral, 24.4%
change and 11.2% sustain, and experts agree only moderately on it (Fleiss' κ = 0.47; Wu et al., 2023). Our own Workshop 6
classifier reaches a test macro-F1 of 0.59, against 0.72 for an expert scored against nine others.

### 3.2 Multi-agent reinforcement learning

A **stochastic game** is defined by:
- a set of agents and a state space;
- a joint action space;
- a transition function;
- one reward function per agent.

LUMA is a turn-based stochastic game with partial observability:
- the therapist observes a *perceived* dialogue state;
- the client additionally observes its own hidden motivation;
- the evaluator observes the sentence representation.

Each agent learns independently, with three algorithms:
- **Double DQN** (Mnih et al., 2015; van Hasselt et al., 2016) learns action values from replayed transitions. The online
  network picks the next action and a periodically synchronised target network evaluates it, which reduces
  overestimation (Lin, 1992).
- **PPO** (Schulman et al., 2017) maximises a clipped surrogate of the policy-gradient objective, with generalised
  advantage estimation (Schulman et al., 2016), so each update stays close to the previous policy.
- **A contextual bandit** is the one-step special case: an action-value network over a context, trained on immediate
  rewards.

**Game-theoretic tools.** For two-player zero-sum matrix games, a mixed-strategy Nash equilibrium (Nash, 1950) can be
computed by linear programming, and its value equals the minimax value (von Neumann, 1928). For general-sum outcomes,
the Pareto frontier collects the joint results that no agent can improve without worsening another.

### 3.3 Representation and generative models from the course

**Autoencoders** learn compact codes by reconstructing their input (Hinton & Salakhutdinov, 2006). Variational
autoencoders add a probabilistic latent (Kingma & Welling, 2014). We use a deterministic autoencoder (W4) to compress
the dialogue state.

**GANs** train a generator against a discriminator (Goodfellow et al., 2014); the Wasserstein variant with gradient
penalty stabilises training (Gulrajani et al., 2017). In imitation learning, a discriminator's judgement can serve as a
reward that pulls a policy towards expert behaviour (Ho & Ermon, 2016). That is how the W5 discriminator enters the
client's reward.

**Text representations** come from RoBERTa (Liu et al., 2019), a robustly trained BERT (Devlin et al., 2019).
