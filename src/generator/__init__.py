"""W2 transformer generator: writes the therapist's sentence for the MI act chosen by the DQN agent.

The reinforcement-learning therapist decides *what to do* (one of 8 MI acts); this module decides *what to say*. It is a
small pretrained instruction-tuned language model (Qwen2.5-0.5B-Instruct), fine-tuned on the therapist turns of the
high-quality AnnoMI training sessions, conditioned on the act, the topic and the last turns of the dialogue.
"""
