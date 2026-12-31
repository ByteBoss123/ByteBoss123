# Call Transcript Extraction With a Decision Trail

**Problem.** A bank's phone calls get turned into text by a machine that makes mistakes. Someone still has to pull out why the customer called and the details (amount, account, address, phone number). A language model can do it, but it sometimes invents a value, and nobody can see why it answered as it did.

**What this does.** It extracts the call reason and details, checks every value against what was said, sends doubtful calls to a person, and records every step so any decision can be traced.

```
retrieve similar past calls (LlamaIndex) -> extract (Qwen2.5-1.5B, open weights) -> check
    check passes            -> accept
    check fails, first time -> repair with a pattern reader, check again
    check fails twice       -> human review
```
LangGraph runs the steps. Weave records each one in a local SQLite store.

## Data
[Gridspace-Stanford Harper Valley](https://github.com/cricketclub/gridspace-stanford-harper-valley): 1,446 recorded phone calls to a fictional bank. **People role-played the calls; they are not real customers.** The input here is the machine transcript, errors included. The answer key is the task each caller was given. Two fields that never change (branch hours, password destination) are left out because they would inflate the score.

The dataset is licensed CC BY 4.0 (Gridspace and Stanford). The result files here quote its made-up task details.

No speaker appears in more than one split. Calls that mix speakers from two splits are dropped.

## Results
Scored once on 81 held-out calls (120 fields) from speakers not seen in training or tuning. The run was planned for 100 calls and stopped at 81 to save time, before any results were read.

| System | Call reason right | Fields right | Whole call right |
|---|---|---|---|
| Model with instructions only | 22.2% | 28.3% | 13.6% |
| Pattern reader baseline | 100% | 83.3% | 75.3% |
| Model + 3 similar calls | 98.8% | 84.2% | 77.8% |
| **Full workflow** | 98.8% | **85.0%** | **79.0%** |

- **Gain over instructions only:** +56.7 points on fields (95% bootstrap CI 44.4 to 69.6).
- **Against the pattern baseline it is a tie:** +1.7 points (CI -4.1 to +7.1). These calls follow a script, which suits hand-written patterns.
- **Review routing:** 69 of 81 calls were accepted and 63 of those (91.3%) were fully right. The 12 sent to a person included 11 of the 17 wrong calls.
- **Decision trail:** all 81 calls have their full set of steps in Weave (`calltrace.tracing.trail`).
- **Tuning:** on 27 development calls, asking the model to try again fixed none of 5 failed calls, so it was replaced by the repair step.

## Limitations
- The calls are scripted and short, with 8 reasons and one reason per call. Real calls are messier.
- The model is small and runs on 2 CPU cores, one call at a time. This is not a production speed test.
- The repair step uses the same pattern reader as the baseline.
- A check can pass a wrong value that also appears in the transcript, for example when the transcript itself misheard a number.
- Weave ran against its local SQLite trace server, not the hosted Weights & Biases service. `weave==0.51.59` is pinned because newer releases drop that server.

## Run
```bash
pip install -r requirements.txt
# clone the dataset; put q15.gguf (Qwen2.5-1.5B-Instruct Q4_K_M), minilm.onnx and tokenizer.json (all-MiniLM-L6-v2) in dl/
PYTHONPATH=src python -m calltrace.evaluate test 100 hvb/data dl results
PYTHONPATH=src python -m calltrace.report results/test_rows.jsonl
PYTHONPATH=src pytest -q tests
```
