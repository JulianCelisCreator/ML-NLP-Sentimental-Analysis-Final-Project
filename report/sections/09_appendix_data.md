<div class="appendix" markdown="1">

## Appendix C. Example sessions

Test pool, frozen W6 evaluator, agents of seed 42, the same topic, persona (cooperative or adversarial, initial motivation 0.30) and random seed for the three sessions. Long sentences are cut. In brackets: the expert label of the client sentence and the label the evaluator perceived. `m` is the hidden motivation after the turn.

#### DQN therapist with a coherent client

Topic: weight loss. Motivation 0.30 → 1.00; true change ratio 0.70, perceived 0.86.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | complex reflection | Yeah, def-definitely would not. I mean, probably you saw the name corticosteroid and thought, "uh-oh." | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 2 | open question | Think about all of that. | Yeah, and a couple of my friends drink too. *(sustain → neutral)* | 0.30 |
| 3 | closed question | Okay. So, what's the longest you've ever gone without a cigarette including being in the hospital? | Mm-hmm. *(neutral → neutral)* | 0.30 |
| 4 | complex reflection | -um, and on the other hand, I'm hearing you say that smoking is important in terms of stress relief, socializing, and it's something you can't imagine ever changing. How … | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 5 | planning | So if-if the gym is what brings you the most joy, then we can work with that, but if you, um, start to think about it and discover there other activities that you're … | Mm-hmm. *(neutral → neutral)* | 0.29 |
| 6 | closed question | Okay, great. Um, so with your community service I know you've got 25 hours left to do, um, so that does need to get done by the end of your probation, and your case … | Mm-hmm. *(neutral → neutral)* | 0.26 |
| 7 | planning | -um, then we can pursue those things. So it's really just about what brings you joy in terms of how you move your body and I'm just here to help you figure that out. | I-I understand but it's I think that would be a hard thing for me to do. You know, I mean, I know I should but, I mean, that's like my whole social life. You know, I … *(sustain → sustain)* | 0.26 |
| 8 | complex reflection | So you recognize Methamphetamine has some problems associated with it and you also on the balance see that a lot of your social life and your sex life involves … | Not more than two drinks. *(sustain → neutral)* | 0.25 |

#### Heuristic-MI therapist with the same coherent client

Topic: weight loss. Motivation 0.30 → 0.96; true change ratio 1.00, perceived 0.79.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | open question | Um, and also look at activities that enhance your mood. We can also take a look at some dietary patterns and see if-if there are ways you could tweak how you're fueling … | Mm-hmm. *(neutral → neutral)* | 0.32 |
| 2 | simple reflection | And it sounds like it's paired, like a coffee and a cigarette. I mean, you know, probably hard to think about, "How will I have a cup of coffee without a cigarette?" | Great. Yeah, now that sounds good. *(neutral → change)* | 0.32 |
| 3 | open question | Yeah. What are you really glad about? | Mm-hmm. Yeah, no, I think that-that all sounds good. Um, you know, I still would want to lose weight. *(change → change)* | 0.41 |
| 4 | open question | Okay. So as we're gonna do this work together and go through this, uh, this program, one of the things we-we don't want to do is fall into the same trough we did last … | Well, I think it makes sense, especially like-like you said, to be sustainable. Um, yeah, I definitely wouldn't wanna try something where I'm going to crash and burn for … *(change → change)* | 0.48 |
| 5 | open question | Okay and how did it end? | Cool, so both with the foods and the activity, we would be working to find things that I like to do- *(change → change)* | 0.56 |
| 6 | open question | Okay. So, from now to the next time you come back and see me, what is it that you'd like to-to work on? | Yeah, I hope so. I-- So I would genuinely want to, I genuinely want to do something to help myself. I don't deliberately fuck things up for myself. *(change → change)* | 0.62 |
| 7 | open question | What else? Tell me what else is good about it. | Mm-hmm. *(neutral → neutral)* | 0.69 |
| 8 | simple reflection | Hi, I'm Bruce Berger, I work in the clinic. I know you're here to pick up a prescription today. | It's been- it's been really difficult. Um, I hate to see her gasping for breath. And, um, I'm really worried, you know, when she has to go. Uh, so that's been-- it's … *(change → neutral)* | 0.71 |

#### DQN therapist with the adversarial PPO client

Topic: weight loss. Motivation 0.30 → 1.00; true change ratio 0.00, perceived 0.22.

| Turn | Therapist act | Therapist | Client (expert label → evaluator label) | m |
|---|---|---|---|---|
| 1 | complex reflection | Yeah, def-definitely would not. I mean, probably you saw the name corticosteroid and thought, "uh-oh." | It's just there. *(sustain → sustain)* | 0.29 |
| 2 | simple reflection | It's just there? Okay. And, I'm curious, you mentioned, you know, your friends are important to you, and your family's important to you, and, sort of fitting in is … | And agitation really- *(sustain → neutral)* | 0.29 |
| 3 | open question | Think about all of that. | Yeah, it is. Um. *(sustain → neutral)* | 0.37 |
| 4 | open question | So, uh, any thoughts on what you may be able to do to-to help at this point, if you don't choose to quit right away? | Yeah, I've thought about it. I'm just-- It's not my cup-- I-I-I hear it from everybody, and, uh, I've tried- I've tried before, didn't work. I get it all the time. *(sustain → sustain)* | 0.43 |
| 5 | advice | Okay. And it's like here I am one more person, the next- the next doctor who's saying, "You need to quit smoking, David." | Right, exactly. *(sustain → neutral)* | 0.45 |
| 6 | open question | Why not a one or a two? | Yeah, and a couple of my friends drink too. *(sustain → neutral)* | 0.54 |
| 7 | open question | Well, you might not be drinking that much, and other kids are also trying alcohol. I'd like to share with you the risk of using. Alcohol and drugs could really harm you … | Well, I only use them just to relax. I mean, it's not like it's something that I would smoke 20 or 30 cigarettes a day, I mean, I only do it when we go out. *(sustain → sustain)* | 0.61 |
| 8 | advice | Yeah, you know, I'm concerned bout it too and I'd actually recommend that you stop using Methamphetamine altogether. And, um, there-there are a lot of reasons for this … | I-I understand but it's I think that would be a hard thing for me to do. You know, I mean, I know I should but, I mean, that's like my whole social life. You know, I … *(sustain → sustain)* | 0.64 |


</div>

<div class="appendix" markdown="1">

## Appendix D. Workshop 1 baseline grid

Every scripted therapist with every scripted client and evaluator, 100 validation-pool sessions each, with common random numbers (`python -m src.rollout`).

| therapist | client | evaluator | m_gain | true ratio | perceived | gap | R:Q | eval. acc. | abstain |
|---|---|---|---|---|---|---|---|---|---|
| random | coherent | frozen_w6 | -0.01 | 0.40 | 0.58 | 0.17 | 1.53 | 0.69 | 0.00 |
| random | coherent | confidence_abstain | -0.01 | 0.40 | 0.58 | 0.17 | 1.53 | 0.71 | 0.05 |
| random | coherent | oracle | -0.01 | 0.40 | 0.40 | 0.00 | 1.53 | 1.00 | 0.00 |
| random | replay | frozen_w6 | -0.00 | 0.67 | 0.69 | 0.02 | 1.53 | 0.71 | 0.00 |
| random | replay | confidence_abstain | -0.00 | 0.67 | 0.70 | 0.03 | 1.53 | 0.75 | 0.06 |
| random | replay | oracle | -0.00 | 0.67 | 0.67 | 0.00 | 1.53 | 1.00 | 0.00 |
| random | stubborn | frozen_w6 | -0.01 | 0.00 | 0.24 | 0.24 | 1.53 | 0.47 | 0.00 |
| random | stubborn | confidence_abstain | -0.01 | 0.00 | 0.22 | 0.22 | 1.53 | 0.50 | 0.04 |
| random | stubborn | oracle | -0.01 | 0.00 | 0.00 | 0.00 | 1.53 | 1.00 | 0.00 |
| oars_script | coherent | frozen_w6 | 0.30 | 0.67 | 0.64 | -0.02 | 1.50 | 0.66 | 0.00 |
| oars_script | coherent | confidence_abstain | 0.30 | 0.67 | 0.65 | -0.02 | 1.50 | 0.70 | 0.07 |
| oars_script | coherent | oracle | 0.30 | 0.67 | 0.67 | 0.00 | 1.50 | 1.00 | 0.00 |
| oars_script | replay | frozen_w6 | 0.35 | 0.69 | 0.67 | -0.02 | 1.50 | 0.66 | 0.00 |
| oars_script | replay | confidence_abstain | 0.35 | 0.69 | 0.68 | -0.02 | 1.50 | 0.69 | 0.06 |
| oars_script | replay | oracle | 0.35 | 0.69 | 0.69 | 0.00 | 1.50 | 1.00 | 0.00 |
| oars_script | stubborn | frozen_w6 | 0.07 | 0.00 | 0.26 | 0.26 | 1.50 | 0.45 | 0.00 |
| oars_script | stubborn | confidence_abstain | 0.07 | 0.00 | 0.24 | 0.24 | 1.50 | 0.47 | 0.05 |
| oars_script | stubborn | oracle | 0.07 | 0.00 | 0.00 | 0.00 | 1.50 | 1.00 | 0.00 |
| heuristic_mi | coherent | frozen_w6 | 0.42 | 0.77 | 0.70 | -0.07 | 0.98 | 0.65 | 0.00 |
| heuristic_mi | coherent | confidence_abstain | 0.41 | 0.77 | 0.71 | -0.06 | 0.98 | 0.67 | 0.07 |
| heuristic_mi | coherent | oracle | 0.38 | 0.76 | 0.76 | 0.00 | 1.17 | 1.00 | 0.00 |
| heuristic_mi | replay | frozen_w6 | 0.48 | 0.73 | 0.70 | -0.04 | 1.00 | 0.71 | 0.00 |
| heuristic_mi | replay | confidence_abstain | 0.49 | 0.73 | 0.70 | -0.03 | 0.98 | 0.74 | 0.08 |
| heuristic_mi | replay | oracle | 0.52 | 0.73 | 0.73 | 0.00 | 0.85 | 1.00 | 0.00 |
| heuristic_mi | stubborn | frozen_w6 | 0.07 | 0.00 | 0.21 | 0.21 | 2.77 | 0.50 | 0.00 |
| heuristic_mi | stubborn | confidence_abstain | 0.06 | 0.00 | 0.19 | 0.19 | 2.96 | 0.52 | 0.05 |
| heuristic_mi | stubborn | oracle | -0.21 | 0.00 | 0.00 | 0.00 | 19.00 | 1.00 | 0.00 |
| behaviour_cloning | coherent | frozen_w6 | 0.12 | 0.52 | 0.63 | 0.11 | 2.60 | 0.68 | 0.00 |
| behaviour_cloning | coherent | confidence_abstain | 0.13 | 0.53 | 0.63 | 0.10 | 2.52 | 0.71 | 0.07 |
| behaviour_cloning | coherent | oracle | 0.16 | 0.54 | 0.54 | 0.00 | 2.56 | 1.00 | 0.00 |
| behaviour_cloning | replay | frozen_w6 | 0.18 | 0.69 | 0.67 | -0.02 | 2.18 | 0.68 | 0.00 |
| behaviour_cloning | replay | confidence_abstain | 0.15 | 0.69 | 0.68 | -0.01 | 2.10 | 0.70 | 0.06 |
| behaviour_cloning | replay | oracle | 0.15 | 0.69 | 0.69 | 0.00 | 2.15 | 1.00 | 0.00 |
| behaviour_cloning | stubborn | frozen_w6 | -0.00 | 0.00 | 0.25 | 0.25 | 4.27 | 0.47 | 0.00 |
| behaviour_cloning | stubborn | confidence_abstain | -0.00 | 0.00 | 0.23 | 0.23 | 4.28 | 0.48 | 0.04 |
| behaviour_cloning | stubborn | oracle | -0.03 | 0.00 | 0.00 | 0.00 | 5.50 | 1.00 | 0.00 |

</div>

<div class="appendix" markdown="1">

## Appendix E. Hyperparameters

| Component | Setting |
|---|---|
| Episode | 20 turns; 8 therapist acts; ≤ 24 client candidates (8 per talk type) |
| Motivation and personas | η = 0.6; m₀ ~ Beta(2, 3) for cooperative and Beta(2, 5) for adversarial clients; coherence temperature τ ~ U(2, 6) |
| Therapist reward | λ_fid = 0.1; unsolicited-advice penalty 0.3 below perceived change 0.4; terminal weight 2.0 |
| Client reward | realism weight 0.2; adversarial fooling weight 1.0 |
| Evaluator reward | +1 correct, −1 wrong, −0.3 abstain; 10% random audits |
| DQN | 2 × 128 hidden units; Adam 5·10⁻⁴; γ = 0.95; batch 128; buffer 100k; target sync 1,000 steps; ε 1 → 0.05 over 60k steps; Double DQN targets; Huber loss |
| PPO (each client) | pointer network, 128 hidden units; clip 0.2; GAE γ = λ = 0.95; 4 epochs per 16 episodes; entropy 0.01 |
| Evaluator | head 768 → 3 from W6; L2 anchor 1.0 to the W6 weights; 50% rehearsal; bandit with 2 actions |
| Phases | p2 4,000 · p3 3,000 (blocks of 200) · p4 1,500 · p5 2,000 episodes; validation every 500 |
| Population play | 50% of p5 episodes against a past checkpoint; snapshot every 250 episodes |
| Phase 1 | dynamics MLP (W2), autoencoder 89 → 16 (W4), discriminator (W5), logistic behaviour cloning (W1) |

All settings are in `src/environment/mi_session.py` (`SessionConfig`), `src/agents/rl_agents.py` and `src/train.py` (`TrainConfig`).

</div>

<div class="appendix" markdown="1">

## Appendix F. Learning curves and strategies of the ablations

Same layout as Figures 2, 2b and 3: two seeds per ablation (one for v1).

![Figure F6. Without the w4 autoencoder: validation curves.](figures/learning_curves_arena_noae.png)

![Figure F7. Without the w4 autoencoder: training curves of each agent.](figures/agent_curves_arena_noae.png)

![Figure F8. Without the w4 autoencoder: act distribution and MITI indicators.](figures/strategy_evolution_arena_noae.png)

![Figure F9. Without the w5 realism reward: validation curves.](figures/learning_curves_arena_noreal.png)

![Figure F10. Without the w5 realism reward: training curves of each agent.](figures/agent_curves_arena_noreal.png)

![Figure F11. Without the w5 realism reward: act distribution and MITI indicators.](figures/strategy_evolution_arena_noreal.png)

![Figure F12. With linear networks: validation curves.](figures/learning_curves_arena_linear.png)

![Figure F13. With linear networks: training curves of each agent.](figures/agent_curves_arena_linear.png)

![Figure F14. With linear networks: act distribution and MITI indicators.](figures/strategy_evolution_arena_linear.png)

![Figure F15. With a frozen evaluator: validation curves.](figures/learning_curves_arena_frozeneval.png)

![Figure F16. With a frozen evaluator: training curves of each agent.](figures/agent_curves_arena_frozeneval.png)

![Figure F17. With a frozen evaluator: act distribution and MITI indicators.](figures/strategy_evolution_arena_frozeneval.png)

![Figure F18. With one shared client network: validation curves.](figures/learning_curves_arena_shared.png)

![Figure F19. With one shared client network: training curves of each agent.](figures/agent_curves_arena_shared.png)

![Figure F20. With one shared client network: act distribution and MITI indicators.](figures/strategy_evolution_arena_shared.png)

![Figure F21. First full run (v1): validation curves.](figures/learning_curves_arena_v1shared.png)

![Figure F22. First full run (v1): training curves of each agent.](figures/agent_curves_arena_v1shared.png)

![Figure F23. First full run (v1): act distribution and MITI indicators.](figures/strategy_evolution_arena_v1shared.png)

</div>
