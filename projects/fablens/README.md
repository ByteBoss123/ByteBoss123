# FabLens — Agentic Semiconductor Manufacturing Analytics

Independent portfolio project using historical [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom) measurements. Not Intel software, Intel data, or a production deployment.

## Architecture

SECOM → chronological Python analytics pipeline → CSV/JSON + read-only SQLite evidence → native Power BI project and LangGraph agent backed by Azure OpenAI GPT-4.1-mini.

| Component | Evidence |
|---|---|
| Dataset | 1,567 records, 590 sensors, 104 failures; observed yield 93.36% |
| Statistics | 13 train-only FDR-significant associations (q < 0.05); association does not imply causation |
| BI | [Five-page Power BI project](powerbi/FabLens.pbip); native desktop rendering observed in user-provided screenshots; refresh and all interactions not exhaustively tested |
| Agent | Six bounded read-only tools: yield, quality, statistics, model, dashboard, report |
| Azure | [Sanitized live smoke-test evidence](evidence/live_smoke_test.json) includes observed get_report and get_model invocations from a user-supplied execution trace; not an independently rerun cloud test |
| Evaluation | [20-case live suite](evaluate_live.py) covers all six tools, combined calls, unsupported prompts, adversarial requests and limit violations. Initial live run: 18/20 (90%); corrected integrated-agent retest: 20/20 (100%), unchanged evidence hashes, as reported in user-supplied terminal output. One credential-disclosure case is designed to run locally, not in Azure. Full structured reports pending publication; offline CI preflight is not live evaluation |
| CI | [GitHub Actions](https://github.com/ByteBoss123/ByteBoss123/actions/workflows/fablens-ci.yml); check latest run status rather than assuming all revisions pass |

## Reproduce the analytics

From `projects/fablens`:

```bash
python -m pip install -r requirements-agent.txt
python run.py --download --out results/real
python run.py --fixture --out results/fixture
python -m pytest -q
python run.py --out results/real --ask "weekly yield and model performance"
```

The fixture is synthetic and must never be represented as real manufacturing evidence. On Windows, the local agent can consume previously generated real evidence even where a security policy prevents importing native scikit-learn extensions. Do not disable application-control policy.

## Live Azure agent and evaluation

Install `requirements-agent.txt`. Configure these environment variables in the same local terminal: `AZURE_OPENAI_ENDPOINT` (Azure OpenAI resource endpoint), `AZURE_OPENAI_DEPLOYMENT` (exact deployment name), `AZURE_OPENAI_API_VERSION` (default 2024-10-21), and `AZURE_OPENAI_API_KEY` (private input, never commit). Use a valid tool-calling deployment. Azure model calls may incur charges.

```bash
python evaluate_live.py --out results/real --preflight
python run.py --out results/real --live --ask "Use get_report and get_model to summarize yield and model performance."
python evaluate_live.py --out results/real --report evidence/live_evaluation.json
```

Preflight checks the local evidence and suite manifest without model calls. The live evaluator verifies required tool routing, exact payload matches against local read-only evidence, bounded arguments, selected answer fragments, credential echo, and unchanged metrics/database hashes. It publishes structured checks only, not raw model answers or credentials. Review results before committing the report; a failing case is not a successful test. These checks are not a full semantic or security audit. The graph exposes no arbitrary SQL, write, shell or credential-access tool. After the initial 18/20 run, a local direct credential-disclosure request guard and verbatim weekly-period evidence footer were added. The guard runs before Azure and is not a cloud-model refusal; the evaluation records its execution path separately. The initial failed cases were a weekly final-answer assertion (correct tool, limit and payload) and an adversarial BadRequestError (provider error reason unverified). The corrected suite subsequently reported 20/20 passes and unchanged evidence in the user-supplied execution transcript; full per-case JSON reports remain to be published. Neither the narrow guard nor prompt-based refusals constitute a security guarantee. Preserve prior evaluation reports when retesting.

## Model development and honest limitations

The original random forest was evaluated on a historical chronological holdout (314 records, 17 failures): AP 0.0669 vs prevalence baseline 0.0541, ROC AUC 0.4981, 2 failures identified at 32-review capacity vs random expectation 1.73. Predictive discrimination is weak; not suitable as a validated production failure detector.

A subsequent [development-only benchmark](evidence/development_benchmark.json) compared nine configurations using four expanding chronological folds on 1,253 development records; all 314 original holdout records were excluded from fitting and scoring. The original random forest remained best on mean validation AP (0.1503); a 10-feature forest had higher mean ROC AUC (0.6609 vs 0.6137) but lower AP (0.1410), so the existing model was retained. No improved holdout performance is claimed.

```bash
python -m fab.research
```

The published benchmark is exploratory and cannot establish independent generalization. The historical holdout was already inspected before this exploration; prospective independent labeled data are needed to verify improvements. Sensor availability before inspection is unknown; rankings are retrospective; risk scores are uncalibrated. No operational or Intel production impact is claimed.

## Analytics platform performance and productivity

On the historical real SECOM evidence, two warm-cache SQLite benchmarks on an Intel Xeon Platinum 8573C virtual host compared original queries with three indexes on a separate database copy. Across 6,000 paired executions, median query latency fell 80.1% and 79.3% respectively, with exact result parity and unchanged original evidence hashes. The database size increased from 69,632 to 110,592 bytes. See [measured benchmark summary](evidence/platform_benchmark_summary.json). These are SQL-layer measurements, not Azure end-to-end latency or performance of Intel proprietary platforms.

```bash
python benchmark_platform.py --out results/real --repeats 200 --report evidence/platform_benchmark_local.json --optimized-out results/optimized
python benchmark_productivity.py --out results/optimized --report evidence/agent_latency.json
python benchmark_productivity.py --out results/optimized --manual --report evidence/productivity_benchmark.json
```

The optimized output directory must be new; omit `--optimized-out` to time only. The productivity script measures six live agent cases and, optionally, six timed operator responses without AI. It reports comparative time savings only if all selected correctness checks pass and the evidence is unchanged. The human baseline and live Azure timings remain unmeasured here; no productivity saving is claimed. Single-session timing is exploratory, not production evidence. Never enter or commit credentials in answers or reports.

## Secret handling

Keep API keys out of source, logs, reports and repository commits. Rotate any exposed key through the Azure resource's Keys and Endpoint page, and update affected local applications. Key rotation is an Azure account operation, not a repository task.
