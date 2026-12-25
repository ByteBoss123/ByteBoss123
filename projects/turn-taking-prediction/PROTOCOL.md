# Evaluation rules, written before any model was scored (Dec 24, 2026)

1. **Split:** AMI's own full-corpus partition. No person appears in more than one of train, dev and test. Test is scored once
   per system, after all choices are made on dev.
2. **Input:** the meeting's mixed close-talking microphones, up to 200 ms after they fall silent. Nothing later. The transcript baseline is
   the one exception and is labeled as such.
3. **Main measure:** average wait before responding to finished speakers, with each system tuned on dev to interrupt 10% of
   mid-turn pauses that a 200 ms check sees. Also reported: the interruption rate that setting actually gives on test.
4. **Policy:** at 200 ms of silence, respond if the model is confident enough that the speaker has finished; otherwise wait
   for a fallback silence limit. Threshold and limit are chosen together on dev. The silence timer has only the limit.
5. **Second measure:** AUROC for finished vs hold. Intervals resample whole meetings (1,000 draws).
6. **Systems:** silence timer; prosody features; Smart Turn v3.2 as published (not trained on AMI by us); Whisper-tiny encoder with a
   trained head; the same with its top layers fine-tuned; words-only from the manual transcript.

**Changed before any scoring:** the corpus server went down, so the audio is the mixed recording from a Hugging Face copy, not
each speaker's own microphone. To bound run time, up to 150 events per meeting are drawn at random.
Smart Turn gets the current turn only, as its documentation asks, with earlier audio blanked.
