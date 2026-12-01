## 8. Domain Integration

### 8.1 Where a system like MI-Arena would sit

MI-Arena is not a chatbot for clients. In every realistic deployment, a trained human stays between the system and the
person who is changing a behaviour. We see three uses, ordered from least to most risky.

1. **Training counsellors.** Trainees learn MI by practising with standardised patients and receiving coded feedback,
   which is expensive: coding a session with MITI takes a trained coder longer than the session itself (Moyers et al.,
   2016; Atkins et al., 2014).
   The client agents of MI-Arena are a cheap practice partner. The adversarial persona is useful precisely because it is
   hard: it rewards reflections and punishes premature advice. The evaluator then gives instant, approximate feedback
   on the trainee's session. This is the use the demo approximates, with the roles reversed (the human plays the
   client).
2. **Supervising real sessions.** A supervisor cannot listen to every recorded session. The evaluator agent, with its
   abstain decision, is a triage tool: it codes the client talk it is confident about and sends the rest to a human.
   Sections 6.8 and 7.1 show why this needs audits: an unchecked coder is confidently wrong on much of the sustain talk,
   and an adaptive coder can drift.
3. **Suggesting the next move.** The therapist agent could propose the next act to a counsellor, for example "a complex
   reflection here". This is the use with the highest risk and the weakest evidence. Our simulator only shows that the
   suggestions maximise the motivation of a simulated client, not of a person.

### 8.2 Do the outputs make sense to an MI expert?

We could not ask MI experts to rate simulated sessions. AnnoMI offers the next best thing: every session in it was
rated by experts as high- or low-quality MI. We compare the act mix of each therapist with the real therapists of each
group. The agents are measured on the test pool, against coherent clients, with the frozen W6 evaluator (60 sessions per
seed; three seeds for the learned therapist).

**Table 7.** Act mix and MITI-style indicators. JS = Jensen–Shannon distance (base 2) between the act distributions;
0 means identical, 1 means disjoint.

| Therapist | Open q. | Simple refl. | Complex refl. | Advice | R:Q | Complex share | JS to high quality | JS to low quality |
|---|---|---|---|---|---|---|---|---|
| AnnoMI, high-quality sessions | 0.15 | 0.17 | 0.15 | 0.01 | **1.23** | 0.47 | 0 | 0.30 |
| AnnoMI, low-quality sessions | 0.25 | 0.07 | 0.04 | 0.10 | 0.31 | 0.38 | 0.30 | 0 |
| behaviour cloning | 0.21 | 0.17 | 0.13 | 0.01 | 0.84 | 0.44 | **0.10** | 0.27 |
| heuristic MI | 0.44 | 0.28 | 0.07 | 0 | 0.78 | 0.20 | 0.64 | 0.67 |
| OARS script | 0.30 | 0.15 | 0.30 | 0 | 1.50 | 0.67 | 0.37 | 0.52 |
| random | 0.11 | 0.13 | 0.14 | 0.12 | 1.15 | 0.52 | 0.36 | 0.31 |
| **DQN (best)** | **0.64** | 0.11 | 0.06 | 0.04 | **0.24** | 0.35 | 0.49 | **0.43** |

![Figure 7. Left: act mix of every therapist and of the real AnnoMI therapists in high- and low-quality sessions. Right: true motivation gain of the best DQN therapist on each test topic; the dashed line is the heuristic baseline's mean over all topics.](figures/domain_validation.png)

**The learned therapist talks more like a low-quality counsellor than a high-quality one.** Its act mix is closer to
the low-quality sessions (JS 0.43) than to the high-quality ones (0.49), and its R:Q ratio (0.24) is close to theirs
(0.31), far from the experts' 1.23. Its share of advice (0.04) is lower than in low-quality sessions, because unsolicited
advice is penalised, but the question-heavy style is the same. An MI trainer reading its sessions would mark them down.

**The ranking by the simulator and the ranking by experts disagree.** The behaviour-cloned therapist is by far the
closest to high-quality counsellors (JS 0.10), and it is the *weakest* non-random therapist in the simulator (+0.16
motivation gain). The DQN is the strongest in the simulator and among the furthest from the experts. This is the domain
form of the main finding of Section 6.3: the simulator's outcome measure is learned from correlations in the data, and
optimising it does not produce expert-like counselling. It also gives a cheap, repeatable check that any future version
should pass: the distance of the learned policy to expert-rated sessions.

### 8.3 Fairness: who gains and who loses

The brief asks whether some agents or users systematically lose. We checked the best DQN therapist on the test pool by
topic and by the client's starting motivation (180 sessions).
- **Topics.** Every test topic gains: the mean motivation gain ranges from +0.47 ("managing life") to +0.64 ("better
  oral health"). Eleven of the twelve topics are above the heuristic's overall mean (+0.49). The gain is unrelated to
  how many training sentences a topic has (Spearman ρ = −0.07). The four test topics that never occur in training
  average +0.59, against +0.56 for the topics seen in training, so unseen topics are not at a disadvantage.
- **Starting motivation.** Clients who start with low motivation (m₀ < 0.25) gain +0.77, those in the middle +0.61, and
  those who start high (m₀ > 0.5) only +0.36. Most of this is a ceiling effect, since motivation cannot exceed 1. It
  means that the motivation gain is not a fair measure across groups: a system judged by it would look best with the
  least motivated clients.

Between the agents themselves, the game is unbalanced by design. The adversarial client wins every session against
every therapist (the true change ratio stays at 0), and the cooperative client cannot lose. This is inherent to the
personas, not a learning artefact, and is why we report the persona of every result.

### 8.4 What the results mean for each use

**The reward-hacking gap is the central domain result.** A counsellor, a supervisor and an automatic coder see the same
transcript differently. When any of them is rewarded through another's judgement, the judgement can be satisfied
without the outcome improving. Section 7.1 shows this happening in a simulator where the truth is known:
- against stubborn or adversarial clients, the frozen W6 coder perceives a change-talk ratio of about 0.2 when the true
  ratio is zero;
- in two of the three seeds, the cooperative PPO client said only neutral sentences, and the coder labelled enough of
  them as change talk to report a change ratio of about 0.8 for sessions that contained no change talk at all;
- the therapist itself learned to exploit the *simulator*: it asks mostly open questions, because the learned client
  dynamics reward them, and ends with a reflection-to-question ratio far below MITI guidance (Section 6.3).

For supervision, the lesson is concrete: automatic MI coding should be used with random audits by human coders, and the
audit rate should be reported. Our evaluator audits 10% of sentences; without the audits and the anchor, the first run's
evaluator drifted from 0.68 to 0.42 accuracy in 2,000 episodes.

**The learned therapist does not follow MI guidance, and that is informative.** The MITI shaping term pays more for
reflections than for questions, yet the agent reflects rarely (R:Q 0.28 on test). The motivation model, learned from
real sessions, says that open questions are followed by more change talk, and the agent follows the larger reward. A
counsellor would recognise the pattern as "question–answer traps" (Miller & Rollnick, 2013). For any use of a learned
counselling policy, this means that fidelity to the method must be a constraint or a large part of the reward, and that
the policy must be audited with MITI indicators, not only with the outcome it was trained on.

**Simulated clients must be checked for diversity.** Cross-play shows that our therapists do not overfit their training
partners (Section 7.4). The reason is not reassuring: the learned clients collapsed to one talk type each (Section 6.5),
so there was little partner-specific behaviour to overfit. Simulated patients used for training must be checked for
the variety of their behaviour, not only for the realism of each sentence. This is also an argument for keeping
scripted clients and past checkpoints in the training mix, as our population phase does.

### 8.5 Safety, privacy and regulation

**Safety layer.** The demo checks every client message for risk phrases about suicide, self-harm, violence and abuse.
When it finds one, it stops the session and shows Colombian crisis lines:
- Línea 192, option 4 (mental health, national);
- Línea 106 (Bogotá);
- 123 (emergencies).

The check is a keyword filter. It has false negatives and must not be presented as a risk assessment.

**Scope statements.** Every screen of the demo states that it is a university research prototype, English only, and not
therapy.

**Privacy.** AnnoMI consists of role-played or publicly available demonstration sessions released for research; it
contains no patient records. The demo runs locally (`127.0.0.1`), stores nothing and sends nothing over the network. A
deployment with real sessions would fall under Colombia's data-protection law (Ley 1581 de 2012), and health data is a
sensitive category under it. Recordings of counselling sessions would need explicit consent and an ethics committee.

**Regulation.** Software that suggests clinical actions can be a medical device. Under the IMDRF framework (2014), a tool
that *informs* the clinical management of a non-serious condition is in the lowest risk category, while one that
*drives* it is higher. The training and supervision uses inform a human; the next-move suggestion begins to drive.
A learned policy that keeps changing after deployment would also need a predetermined change-control plan (FDA, 2021).

### 8.6 Limits of the domain evidence

- **The simulator is learned from the same corpus.** The dynamics model, the client candidates and the evaluator all come
  from AnnoMI. A therapist that does well in MI-Arena does well against a model of AnnoMI clients. This is a strong
  limitation, and it is shared by every simulator-based dialogue study (Schatzmann et al., 2006).
- **Motivation is a single number.** Real readiness to change has several dimensions (importance, confidence, readiness),
  and clients differ in how they express it. Our `m` is one scalar per client, driven by talk-type dynamics.
- **Role-played, English-language data.** AnnoMI sessions are demonstrations, often of good and bad practice on purpose.
  The language, culture and topics are those of English-speaking demonstration videos; a Spanish-speaking population in
  Colombia would need its own data.
- **No human evaluation of the therapist.** We did not ask MI experts to rate sessions produced by the agent. The demo
  allows this, and it is the first study we would run next (Section 9.2).
