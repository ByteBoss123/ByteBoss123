# First study: a decent score, almost no time saved

When someone goes quiet, a voice assistant has to decide whether they are done or only thinking. Answer too soon and it
interrupts. Wait too long and it feels slow. Most systems use a silence timer. This project measures how much better
a model does by listening to *how* the last words were said.

**Stack:** Python, PyTorch, Whisper, Silero VAD, ONNX Runtime, scikit-learn

**Data:** [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0), 77 recorded meetings with 151 people. Every silence of
200 ms or more with nobody else talking is one decision: 11,417 were sampled. In test, 81% were pauses and 19% were finished turns.
Splits follow AMI's own partition, so nobody in the test meetings was heard in training.

The rules in [`PROTOCOL.md`](PROTOCOL.md) were written before any model was scored.

## Results on 16 unseen meetings (2,347 decisions)

| System | AUROC (95% CI) |
|---|---|
| Last three words, from the manual transcript | 0.581 (0.551 to 0.613) |
| Pitch, loudness and rhythm features | 0.628 (0.607 to 0.649) |
| [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3), as published | 0.638 (0.608 to 0.673) |
| Whisper-tiny encoder, top two layers fine-tuned | 0.762 (0.720 to 0.802) |
| **Whisper-tiny encoder, frozen, with a logistic head** (best on dev) | **0.779** (0.745 to 0.809) |

**What a person would notice**, compared with a silence timer that interrupts equally often:

| Setting (chosen on dev) | Pauses interrupted | Wait after a finished turn | Timer's wait | Time saved (95% CI) |
|---|---|---|---|---|
| 5% target | 4.5% | 1.80 s | 1.79 s | none |
| 10% target (main) | 10.0% | 1.35 s | 1.41 s | 0.05 s (-0.03 to 0.13), not significant |
| 20% target | 23.0% | 0.80 s | 0.96 s | **0.16 s (0.05 to 0.23)** |

![Wait against interruptions](reports/tradeoff.png)

The curve uses the best settings on the test meetings, so it shows what the score could support, not a tuned result.

## What I learned

- **A better score didn't fully become a better experience.** At the strict setting fixed in advance, the gain over a timer isn't
  statistically clear. A few confident mistakes use up the whole interruption budget.
- **Fine-tuning didn't help.** Dev AUROC peaked after two passes and then fell while training loss kept dropping. 6,384 examples
  were too few to improve on frozen features.
- **Long thinking pauses are the hard case.** AUROC is 0.80 against pauses under half a second and 0.71 against pauses over one second.
- **The timing labels needed care.** The corpus's word timings hide most pauses under a second, so pauses are found with
  voice activity detection instead.

## Limits

- These are meetings between several people, not one person talking to an assistant. "Finished" means someone else took the floor, or 3 s of silence.
- Smart Turn was built for voice assistants and was not trained by me on AMI. This is a test outside its intended setting, not a ranking of it.
- Audio is the mixed close-talk recording, so earlier speakers can be heard in the 8-second window.
- The equal-interruption comparison was added after the main results were seen. The policy decides once, at 200 ms; a system that keeps
  listening could do better.
- The transcript baseline is a simple word model, not a language model.
- One training seed. English only.

