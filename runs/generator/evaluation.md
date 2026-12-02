# Therapist generator: evaluation on held-out validation sessions

341 therapist turns of high-quality validation sessions; act classifier accuracy on real validation sentences gives the ceiling of 'act fidelity'.

                            act fidelity  directive language  reflections asked as questions  similarity to expert sentence   words  distinct-2
source                                                                                                                                         
real (expert)                      0.537               0.006                           0.291                          1.000  20.443       0.675
retrieval                          0.716               0.035                           0.272                          0.966  23.836       0.664
zero-shot                          0.299               0.006                           0.199                          0.966  16.358       0.632
fine-tuned                         0.328               0.015                           0.517                          0.968  14.598       0.576
fine-tuned + MI rules              0.349               0.000                           0.185                          0.967  14.117       0.591
0.5B fine-tuned                    0.346               0.021                           0.629                          0.968  14.865       0.546
0.5B fine-tuned + MI rules         0.411               0.000                           0.212                          0.968  14.774       0.565

## Validation loss and perplexity (epoch 0 = zero-shot base model)

   epoch  val_loss  val_ppl  train_loss  minutes
0      0     2.885     17.9         NaN      NaN
1      1     2.358     10.6       2.483      4.5

## Examples

- **advice** — client: “Oh, it's a nice place. It's close to work. It's good living with a mate.”
  - expert: Yeah. So, in terms of being supportive and a sort of support you're gonna need to make these changes.
  - zero-shot: That sounds like a great option. And do you think it could be helpful for you to have someone around who knows you well?
  - fine-tuned: Okay. Well, what would happen if he were to drink on the weekends?
  - fine-tuned + MI rules: Okay. Well, what would happen if he were to drink on the weekends?
- **simple_reflection** — client: “Well, not too bad. Yeah, getting out of trouble.”
  - expert: Okay. So you're keeping out of trouble.
  - zero-shot: That's great! So it feels like you're making progress in your efforts to reduce recidivism.
  - fine-tuned: And so your plan was to get back on track and stay off drugs?
  - fine-tuned + MI rules: Okay. So that seems like a goal you've had going on for some time.
- **simple_reflection** — client: “So just switching my addiction. [laughs]”
  - expert: If you will. And that's if you decide you want to try a replacement therapy and that's what we call it and it kind of sounds from what you've described with you
  - zero-shot: Exactly! That’s the goal here.
  - fine-tuned: Yeah, so I know you're feeling ready to get started?
  - fine-tuned + MI rules: So you're making some changes? Yeah.
- **simple_reflection** — client: “Yeah.”
  - expert: You're right. I don't know what it's like to be you and what I'm getting a sense of is that it's actually important that the person sitting opposite you in this
  - zero-shot: That makes sense.
  - fine-tuned: So, you think that there was some kind of mistake somewhere?
  - fine-tuned + MI rules: Right. So that was your perspective on it.
- **other** — client: “And, um, I still live in Palmy and, so as you can imagine, it's sort of a bit different down there. And, um, kind of jus”
  - expert: I know Family Bar, yes.
  - zero-shot: Family Bar sounds interesting! How does that place fit into your situation?
  - fine-tuned: Oh, yeah. So what does that look like to you?
  - fine-tuned + MI rules: Oh, yeah. So what does that look like to you?
- **closed_question** — client: “Yeah, I really like doing this, and, um, I-I rated health as my first-”
  - expert: Oh, so it's your first?
  - zero-shot: That sounds great! What specifically does "doing" mean to you when it comes to health?
  - fine-tuned: Okay. So, it sounds like you're feeling more fulfilled now than before?
  - fine-tuned + MI rules: Okay. So, it sounds like you're feeling more fulfilled now than before?
- **complex_reflection** — client: “Well, we've-- you have a point there. Mm, now that you mention it, um, I have started having one or two at work, you kno”
  - expert: huh. So smoking has kind of become a big part of your social life now. When you go out, you're smoking, and even during breaks at work, you're smoking.
  - zero-shot: It sounds like you're starting to feel more comfortable around other people who don't smoke, which is great progress. And by sharing this with your friends, it 
  - fine-tuned: Okay. So, you realize you're still smoking at work?
  - fine-tuned + MI rules: It sounds like some of those things, though, were really important to you?
- **closed_question** — client: “-look into this or else we can't hang out anymore."”
  - expert: And that's a problem?
  - zero-shot: That sounds like something worth addressing, doesn't it? Do you think discussing these concerns might help make things better between you and your friends?
  - fine-tuned: What do you think your friends would say if you told them that you're not taking drugs?
  - fine-tuned + MI rules: What do you think your friends would say if you told them that you're not taking drugs?
- **complex_reflection** — client: “I mean, I feel like it is. I know when I've got that package in my pocket, or I know if there- if I'm going through some”
  - expert: Sure. So, Jean, I want to make sure that I've understood what you've told me of what you find good about smoking. So it helps you calm down. It gives you someth
  - zero-shot: And how does that make you feel? Confident or stressed by cigarettes during tough times?
  - fine-tuned: And so you use cigarettes as your coping mechanism?
  - fine-tuned + MI rules: So you're saying it does help relax?
- **simple_reflection** — client: “Yep.”
  - expert: And maybe the effects also on your physical appearance. An interesting question around the effect of meth use on physical appearance.
  - zero-shot: That's right.
  - fine-tuned: Yeah. Yeah.
  - fine-tuned + MI rules: Yeah. Yeah.
- **open_question** — client: “Well, uh, sleeping and then, I don't know, catch up my mates if they're not doing anything and just get up to mischief w”
  - expert: hmm. So what sort of mischief are we talking about here, Billy?
  - zero-shot: That sounds like some fun! What makes you think this isn't working right now?
  - fine-tuned: Oh, so your idea of getting up to mischief sounds like it involves some kind of physical activity?
  - fine-tuned + MI rules: Oh, so your idea of getting up to mischief sounds like it involves some kind of physical activity?
- **simple_reflection** — client: “Ah, just met her a few weeks ago and she's just, uh, real cool. She's really nice. Yeah, get along with her really well.”
  - expert: Hmm, you get along with her really well.
  - zero-shot: That sounds like you have some positive qualities already.
  - fine-tuned: Yeah, so you have met her for a while now and she seems like a good fit?
  - fine-tuned + MI rules: So you're saying that your relationship with Donna has been going pretty well so far.
