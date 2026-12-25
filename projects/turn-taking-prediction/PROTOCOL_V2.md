# Second study: rules written before any of its models was scored (Dec 24, 2026)

The first study ([`PROTOCOL.md`](PROTOCOL.md)) found a decent score but almost no time saved at the strict setting. Its test meetings have now been
seen, so they can't judge an improved model.

1. **Final test:** the 22 AMI meetings (EN2003, EN2004, EN2005, EN2009, ES2003, ES2006, ES2014, TS3012) whose audio had not been downloaded in the first study and whose
   30 people appear in no other meeting. Scored once, after the model and policy are fixed on dev.
2. **Dev:** the first study's dev and test meetings together. **Train:** every other meeting, leaving out any that share a person with dev.
3. **Labels** are unchanged from the first study. Up to 150 events per train or dev meeting and 250 per final-test meeting, drawn at random.
4. **Changes being tried:** Whisper-small instead of tiny; more meetings; the speaker's own earlier pauses in the same meeting (past events only);
   and a policy that sets the waiting time for each pause from its predicted pause lengths, instead of "answer now or wait for the limit".
5. **Main measure:** seconds saved against a silence timer that interrupts exactly as many final-test pauses, at the setting tuned on dev to 10%
   interruptions. Also at 5% and 20%, and AUROC. Intervals resample whole meeting groups (series with the same people), 2,000 draws.
6. All systems from the first study's comparison that need no retraining (silence timer, Smart Turn v3.2) are scored on the same final test.
7. The result is reported whichever way it comes out.

**Fixed before the final run:** layer 10 features with prosody and speaker history for the frozen model; one training pass for the fine-tuned one
(dev results fell after that); the reported system is whichever of frozen, fine-tuned or their average saves most on dev at 10%.
ES2010d is left out because its file is not single-channel audio.
