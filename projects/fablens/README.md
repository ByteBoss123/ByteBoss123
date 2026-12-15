# FabLens — Agentic Semiconductor Manufacturing Analytics

Independent portfolio project, not Intel software or production data. UCI SECOM is the intended real dataset (https://archive.ics.uci.edu/dataset/179/secom). The initial local implementation passed 32 fixture tests; real-data and live model results must be verified separately.

This public project provides a reproducible semiconductor analysis pipeline, a bounded read-only analytics assistant, and CI. The workflow regenerates evidence from the source files. No credentials, raw datasets, or synthetic results presented as actual manufacturing measurements are published.

Run `pip install -r requirements.txt` and `python fablens.py --fixture --out results/fixture` or `python fablens.py --download --out results/real`. Run `python -m pytest -q` after generating the fixture. Use `python fablens.py --out results/real --ask "weekly yield and model performance"` for deterministic tool routing. Add `--live` only with a configured OPENAI_API_KEY and installed LangGraph dependencies. See CI run logs and artifacts for actual verification status.

Historical process sensor availability at the time of prediction is unknown. Statistical associations do not establish causation; top-capacity review results are retrospective, and risk scores are uncalibrated. Native Power BI Desktop rendering requires a Windows environment and is not claimed.
