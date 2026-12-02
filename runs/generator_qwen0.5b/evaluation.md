# Therapist generator: evaluation on held-out validation sessions

341 therapist turns of high-quality validation sessions; act classifier accuracy on real validation sentences gives the ceiling of 'act fidelity'.

                       act fidelity  directive language  reflections asked as questions  similarity to expert sentence   words  distinct-2
source                                                                                                                                    
real (expert)                 0.537               0.006                           0.291                          1.000  20.443       0.675
retrieval                     0.716               0.035                           0.272                          0.966  23.836       0.664
zero-shot                     0.208               0.003                           0.185                          0.967  18.070       0.674
fine-tuned                    0.372               0.038                           0.550                          0.969  15.147       0.547
fine-tuned + MI rules         0.405               0.000                           0.119                          0.968  14.842       0.572

## Validation loss and perplexity (epoch 0 = zero-shot base model)

   epoch  val_loss  val_ppl  train_loss  minutes
0      0     2.907   18.295         NaN      NaN
1      1     2.483   11.977       2.537    2.727
2      2     2.537   12.639       1.728    5.446

## Examples

- **advice** — client: “Oh, it's a nice place. It's close to work. It's good living with a mate.”
  - expert: Yeah. So, in terms of being supportive and a sort of support you're gonna need to make these changes.
  - zero-shot: Absolutely! If you're thinking about living here, you might also like to consider the availability of transportation options from your current home, such as car
  - fine-tuned: And what would be some consequences to living here?
  - fine-tuned + MI rules: And what would be some consequences to living here?
- **simple_reflection** — client: “Well, not too bad. Yeah, getting out of trouble.”
  - expert: Okay. So you're keeping out of trouble.
  - zero-shot: Great news! Getting out of trouble sounds like an accomplishment.
  - fine-tuned: hmm. And where do you think you're going from here?
  - fine-tuned + MI rules: Okay. So, your crime rate has gone down, and now it sounds like things are going well, but there's still some problems with alcohol.
- **simple_reflection** — client: “So just switching my addiction. [laughs]”
  - expert: If you will. And that's if you decide you want to try a replacement therapy and that's what we call it and it kind of sounds from what you've described with you
  - zero-shot: Exactly! It’s amazing how much easier quitting can be when you’re doing it yourself, isn’t it?
  - fine-tuned: Oh, so you know how to do that?
  - fine-tuned + MI rules: Oh, you're lucky to have found that.
- **simple_reflection** — client: “Yeah.”
  - expert: You're right. I don't know what it's like to be you and what I'm getting a sense of is that it's actually important that the person sitting opposite you in this
  - zero-shot: Absolutely, and that’s why it can be tough to grasp some of these complex issues.
  - fine-tuned: So, you know that there's some people who have been involved in crime.
  - fine-tuned + MI rules: So, you know that there's some people who have been involved in crime.
- **other** — client: “And, um, I still live in Palmy and, so as you can imagine, it's sort of a bit different down there. And, um, kind of jus”
  - expert: I know Family Bar, yes.
  - zero-shot: Family Bar sounds interesting! How does it sound?
  - fine-tuned: Family Bar is pretty big. It's not a place where you go alone.
  - fine-tuned + MI rules: Family Bar is pretty big. It's not a place where you go alone.
- **closed_question** — client: “Yeah, I really like doing this, and, um, I-I rated health as my first-”
  - expert: Oh, so it's your first?
  - zero-shot: That sounds great! What other areas of life have you noticed improving recently?
  - fine-tuned: Okay, so what would be some of the things that you might want to work on?
  - fine-tuned + MI rules: Okay, so what would be some of the things that you might want to work on?
- **complex_reflection** — client: “Well, we've-- you have a point there. Mm, now that you mention it, um, I have started having one or two at work, you kno”
  - expert: huh. So smoking has kind of become a big part of your social life now. When you go out, you're smoking, and even during breaks at work, you're smoking.
  - zero-shot: It sounds like you're enjoying your break and enjoying the sweet taste of the peach flavor from the Swisher Sweets. It seems like you're finding some enjoyment 
  - fine-tuned: hmm. That's fantastic, and I love that.
  - fine-tuned + MI rules: hmm. That's fantastic, and I love that.
- **closed_question** — client: “-look into this or else we can't hang out anymore."”
  - expert: And that's a problem?
  - zero-shot: That makes sense. We could discuss this more closely together after we talk through our concerns.
  - fine-tuned: hmm. So, if you were to go ahead and try to talk to them about it, would that be something that you could do?
  - fine-tuned + MI rules: hmm. So, if you were to go ahead and try to talk to them about it, would that be something that you could do?
- **complex_reflection** — client: “I mean, I feel like it is. I know when I've got that package in my pocket, or I know if there- if I'm going through some”
  - expert: Sure. So, Jean, I want to make sure that I've understood what you've told me of what you find good about smoking. So it helps you calm down. It gives you someth
  - zero-shot: Yes, and you're right to see how that works for others as well. It's part of our coping mechanism, but also something we can choose to use more consciously.
  - fine-tuned: Hmm. So you're thinking about it at times?
  - fine-tuned + MI rules: hmm. That would be good.
- **simple_reflection** — client: “Yep.”
  - expert: And maybe the effects also on your physical appearance. An interesting question around the effect of meth use on physical appearance.
  - zero-shot: That's great to hear! It does show how much it affects you personally and professionally.
  - fine-tuned: Yeah. So there's some things going on here too.
  - fine-tuned + MI rules: Yeah. So there's some things going on here too.
- **open_question** — client: “Well, uh, sleeping and then, I don't know, catch up my mates if they're not doing anything and just get up to mischief w”
  - expert: hmm. So what sort of mischief are we talking about here, Billy?
  - zero-shot: Oh wow, that sounds like some of your friends are starting to take things out on you! It's important to set clear boundaries, but sometimes people need space to
  - fine-tuned: Oh, so when you're not working, how does that go on?
  - fine-tuned + MI rules: Oh, so when you're not working, how does that go on?
- **simple_reflection** — client: “Ah, just met her a few weeks ago and she's just, uh, real cool. She's really nice. Yeah, get along with her really well.”
  - expert: Hmm, you get along with her really well.
  - zero-shot: That sounds great! Let's continue from where you left off.
  - fine-tuned: hmm. Well, you've got some good things going on at home.
  - fine-tuned + MI rules: hmm. Well, you've got some good things going on at home.
