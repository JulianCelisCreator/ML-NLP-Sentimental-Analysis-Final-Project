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

### 8.2 What the results mean for each use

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

### 8.3 Safety, privacy and regulation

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

### 8.4 Limits of the domain evidence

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
