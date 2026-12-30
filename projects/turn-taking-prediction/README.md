# Finished or Just Pausing? Turn-Taking from Real Conversations

When someone goes quiet, a voice assistant has to decide whether they are done or only thinking. Answer too soon and it
interrupts. Wait too long and it feels slow. Most systems use a silence timer. This project measures how much sooner an assistant
could answer, without interrupting more, by listening to *how* the last words were said.

**Result:** on 22 meetings with 30 people the model never heard, it answered finished speakers **0.20 s sooner (1.18 s instead of 1.38 s, 14%)**
than a silence timer that interrupts exactly as often (95% CI 0.10 to 0.27 s). It was faster in all seven groups of speakers.

**Stack:** Python, PyTorch, Whisper, Silero VAD, ONNX Runtime

![Wait against interruptions](reports/v2_tradeoff.png)

## How it works

1. **Find the pauses.** Every silence of 200 ms or more with nobody else talking is one decision, in 169 meetings from the
   [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0).
2. **Listen.** Whisper-small's encoder hears the last 8 seconds. One model uses it unchanged, the other fine-tunes its top four layers, and their
   predictions are averaged. Both also see pitch and loudness, and how long this person's earlier pauses were.
3. **Choose a wait.** The model predicts how likely the speaker is to come back after each possible wait, then picks the wait with the lowest
   expected cost. One number, tuned on development meetings, sets how careful it is.

## Final test (5,215 decisions, scored once)

| System | AUROC (95% CI) | Pauses interrupted | Wait | Timer's wait | Time saved (95% CI) |
|---|---|---|---|---|---|
| Pitch and loudness | 0.57 (0.56 to 0.59) | 7.8% | 1.35 s | 1.34 s | -0.01 s (-0.05 to 0.03) |
| Speaker's earlier pauses | 0.63 (0.59 to 0.67) | 8.5% | 1.25 s | 1.28 s | 0.04 s (0.01 to 0.10) |
| [Smart Turn v3.2](https://huggingface.co/pipecat-ai/smart-turn-v3) score, same waiting policy | 0.63 (0.61 to 0.66) | 6.7% | 1.41 s | 1.41 s | 0.00 s (-0.04 to 0.08) |
| Whisper-small, frozen | 0.79 (0.76 to 0.81) | 7.4% | 1.20 s | 1.38 s | 0.18 s (0.09 to 0.23) |
| Whisper-small, fine-tuned | 0.78 (0.75 to 0.81) | 7.3% | 1.18 s | 1.38 s | 0.20 s (0.09 to 0.28) |
| **Average of the two** (chosen on dev) | **0.79** (0.76 to 0.82) | 7.3% | **1.18 s** | 1.38 s | **0.20 s** (0.10 to 0.27) |

Settings were tuned to interrupt 10% of pauses on the development meetings and came out lower on the final test. At the stricter 5%
setting the saving is 0.25 s (0.14 to 0.34), and at 20% it is 0.23 s (0.14 to 0.32).

## What changed from the first study

The [first study](FIRST_STUDY.md) saved only 0.05 s at its main setting, which could have been chance. This one used a larger Whisper model, 113
training meetings instead of 43, and a waiting time chosen for each pause. AUROC barely moved (0.78 to 0.79, on different meetings).
The changes were made together, so I can't say how much each one added.
The first test meetings had been seen, so they became development data and the final test used meetings no part of the project had
touched. Rules and choices were committed before scoring: [`PROTOCOL_V2.md`](PROTOCOL_V2.md).

**Fine-tuning still adds little.** Averaging it with the frozen model wasn't clearly better than the frozen model alone, and results on
the development meetings got worse after one training pass.

## Limits

- These are meetings between several people, not one person talking to an assistant. "Finished" means someone else took the floor, or 3 s of silence.
- 1.18 s is still slower than people, who often answer within a quarter of a second. Interrupting about 7% of pauses is also still noticeable.
- The seven groups differ a lot, from 0.04 s to 0.27 s saved, and seven is a small number for the intervals.
- Smart Turn was built for voice assistants and wasn't retrained here, so this isn't a ranking of it.
- The manual transcript is used to tell speakers apart, including for their earlier pauses. A real system would need to do that itself.
- Waits don't include the time the model takes to run. One fine-tuning seed. English only.

## Run

```bash
pip install -r requirements.txt && export PYTHONPATH=src
bash scripts/download.sh
python -m turntaking.v2.prepare 0 1     # find pauses, cut audio
python -m turntaking.v2.encode          # Whisper-small, Smart Turn and prosody features
python -m turntaking.v2.explore         # compare options on development meetings
python -m turntaking.v2.tune_audio 0    # fine-tune, about an hour on 2 CPU cores
python -m turntaking.v2.final 1         # final test
pytest -q
```

## Reproducible follow-up audit

See [the saved-prediction audit](POSTHOC_AUDIT.md) for the exact-rate timer comparison, paired bootstrap, calibration, tail latency and leave-one-meeting-series-out analysis. No new training or threshold selection was performed.
