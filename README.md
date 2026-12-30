# Amarnath Reddy Ganta

**Machine Learning Engineer | Data Scientist | Data Engineer**

M.S. Data Analytics Engineering, George Mason University (May 2026). I build machine learning models, data pipelines and LLM applications, and I document how each one was tested and where it falls short.

[LinkedIn](https://www.linkedin.com/in/amarnath-reddy-ganta) · Fairfax, VA · Open to relocation · Open to ML Engineer, Data Scientist, Data Engineer and Applied AI Engineer roles

## Featured projects

| Project | Result | Stack |
|---|---|---|
| [Billion-Row Weather Data Warehouse](https://github.com/ByteBoss123/Billion-Row-Weather-Data-Warehouse) | Loaded 3.26B NOAA rows (114 GB) in 19 minutes with zero lost rows; cut a representative query from 148 s to 2.9 s | PySpark, AWS EMR Serverless, S3, Parquet |
| [Drive Failure Lakehouse](https://github.com/ByteBoss123/drive-failure-lakehouse) | With 10 inspections a day, caught 75 of 148 failing drives, against 49 for the error-counter rule | Databricks, Delta Lake, PySpark, MLflow, Unity Catalog |
| [Financial Document RAG Evaluation](https://github.com/ByteBoss123/Financial-Document-RAG-Evaluation-System) | Cut false alarms from 96% to 3% on 1,052 restated held-out answers while still catching 98.4% of injected wrong figures | RAG, FAISS, FastAPI, Amazon Bedrock, AWS Lambda |
| [Ad Incrementality Warehouse](https://github.com/ByteBoss123/ad-incrementality-dbt) | Measured +27.1% visits and +59.4% conversions caused by ads in a 13.98M-user randomized experiment | dbt, Snowflake, SQL, Airflow, Tableau |
| [Provider Fraud Graph](https://github.com/ByteBoss123/provider-fraud-graph) | Link prediction reached 0.980 ROC-AUC on 200,000 held-out edges (baseline 0.917) in a graph of 318,056 Medicare providers | Neo4j, XGBoost, AWS Lambda, LangGraph, Azure AI Search |
| [Legal Holding Prediction](https://github.com/ByteBoss123/Legal-Case-Holding-Prediction-LoRA) | Fine-tuned a 1.5B open LLM with LoRA from 58.1% (zero-shot) to 77.4% test accuracy using 5,000 training examples | PyTorch, Hugging Face, LoRA |

These are project evaluation results, not production metrics. Each repository covers its data, method and limitations.

## Speech and conversational AI

- [Turn-taking prediction](projects/turn-taking-prediction): on 5,215 saved held-out decisions from 22 AMI meetings, the development-selected Whisper ensemble saved 192 ms (14%) versus an exact-rate silence timer at 7.25% mid-turn interruption (95% meeting-series bootstrap interval 93–258 ms). Offline policy delay, not live inference latency. [Reproducible audit](projects/turn-taking-prediction/POSTHOC_AUDIT.md).
- [Speaker-aware speech LLM](https://github.com/ByteBoss123/bytes_work/tree/main/speaker-aware-speech-llm): Whisper encoder, Qwen and LoRA for audio-to-transcript and intent; training and evaluation code. No new WER claim without model outputs.
- [Agent trajectory evaluation](https://github.com/ByteBoss123/agent-trajectory-quality-eval): deterministic replay and outcome/consent audit of 1,980 public customer-service conversations; 55 passing conversations with writes flagged by a confirmation proxy.

## More work by area

- **Data engineering:** [Kafka/Java event pipeline](https://github.com/ByteBoss123/newsfeed-event-pipeline) · [Market data reconciliation (Airflow)](https://github.com/ByteBoss123/market-data-reconciliation-pipeline) · [Card transaction features on EMR](https://github.com/ByteBoss123/Card-Transaction-Feature-Pipeline) · [Scala Spark data quality](https://github.com/ByteBoss123/grocery-retail-data-quality)
- **Applied AI and NLP:** [Customer message routing](https://github.com/ByteBoss123/AI-Powered-Customer-Servicing-Pipeline-AWS-ECS-Fargate-) · [Auto parts shopping assistant (LangGraph)](projects/auto-parts-shopping-assistant) · [Agent trajectory evaluation](https://github.com/ByteBoss123/agent-trajectory-quality-eval) · [Turn-taking prediction](projects/turn-taking-prediction)
- **Risk and fraud:** [Fair-lending credit risk](https://github.com/ByteBoss123/CreditDesert-Fairness-Gated-Credit-Risk-Modeling-Adverse-Impact-Auditing-System) · [Subprime auto charge-offs](https://github.com/ByteBoss123/Subprime-Auto-Loan-Charge-Off-Risk) · [Windows threat detection](https://github.com/ByteBoss123/process-lineage-threat-detection)
- **Experimentation and forecasting:** [abstats (A/B testing package)](https://github.com/ByteBoss123/abstats) · [Driver incentive pricing](https://github.com/ByteBoss123/driver-pricing-marketplace) · [Restaurant demand forecasting](https://github.com/ByteBoss123/restaurant-demand-ai) · [Loan process mining](https://github.com/ByteBoss123/bankops-process-intelligence)
- **Life sciences:** [Bioassay selectivity and dose-response curve fitting](projects/bioassay-analytics)
- **Workforce and market intelligence:** [Veteran labour market analysis on ACS microdata](projects/veteran-workforce-intelligence)
- **GPU computing:** [CUDA C++ quant risk engine](https://github.com/ByteBoss123/gpu-quant-risk-engine)

## Experience

- **Data Engineer, Pearmund Cellars (Capstone)** (Jan 2026 – Sep 2026): Modeled 3M+ point-of-sale, inventory and harvest records in PostgreSQL, cut the nightly ETL from 80 to 44 minutes, and built three Tableau KPI dashboards.
- **Machine Learning Engineer Co-Op, CEC TechConnect DC** (Feb 2026 – Apr 2026): Built a LangChain assistant that matched trusted records on 147 of 150 fields (98%), a PyTorch image-screening model (91% precision and 82% recall on the good-condition class), and an Apache Beam pipeline over 7 sources.
- **Data Science Intern, Smart Mieten Tech** (Apr 2023 – Apr 2024): Built an XGBoost fraud model on 300K+ pharmacy claims that cut false positives 20%, and a churn model (0.91 ROC-AUC against a 0.78 baseline) whose outreach raised 90-day retention 3.2 points in a 10,000-customer A/B test.
- **Data Analyst Intern, Pantechelearning** (Dec 2021 – Jan 2023): Raised dropout-prediction precision from 50% to 64% across 5,000+ learners and automated SQL data-quality checks behind six Tableau dashboards.

## Technical skills

- **Languages:** Python, SQL, R, Java, Scala, C++
- **Machine learning:** scikit-learn, XGBoost, LightGBM, PyTorch, NLP, computer vision, forecasting, A/B testing, SHAP
- **Applied AI:** LLMs, RAG, LangChain, LangGraph, LLM evaluation, LoRA fine-tuning, vector search
- **Data engineering:** PySpark, Apache Airflow, Apache Beam, Kafka, dbt, Snowflake, Databricks, Delta Lake, PostgreSQL
- **Cloud and MLOps:** AWS, GCP, Azure, Docker, MLflow, FastAPI, GitHub Actions
- **BI:** Tableau, Power BI, Excel

## Education and certifications

- **M.S. Data Analytics Engineering**, George Mason University, May 2026
- **B.Tech Computer Science and Engineering**, GITAM University, 2024
- Deep Learning Specialization (DeepLearning.AI) · Google Advanced Data Analytics · Databricks Fundamentals · AWS Academy Data Engineering · PCAP Certified Associate Python Programmer
