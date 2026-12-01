# Example sessions (test pool, frozen W6 evaluator, seed 42 agents)

### DQN therapist with a coherent client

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

### Heuristic-MI therapist with the same coherent client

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

### DQN therapist with the adversarial PPO client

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
