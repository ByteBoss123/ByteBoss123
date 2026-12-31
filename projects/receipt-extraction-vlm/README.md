# Receipt Data Extraction: Vision Language Model vs OCR and Rules

**Problem.** A back office gets scanned receipts and needs four fields from each: company, date, address and total. The usual way is to turn the image into text (OCR) and pick the fields with rules. Can a vision language model that reads the image directly do better, and where does it fail?

**What this does.** It runs both on the same 376 receipts and scores each field.

## Data
[ICDAR 2019 SROIE](https://github.com/zzzDavid/ICDAR-2019-SROIE): 626 scanned receipts with answer keys. The rules were written on 250 receipts (`split.json`, dev) and both systems were scored on the other 376. The images are not copied here.

## Results
Share of fields that exactly match the answer key after cleaning up spacing, date format and number format.

| System | Company | Date | Address | Total | Average | All four right |
|---|---|---|---|---|---|---|
| OCR (RapidOCR) + rules | 49.7% | 85.4% | 16.2% | 78.7% | **57.5%** | 11.4% |
| Llama 4 Scout on Amazon Bedrock | 66.2% | 98.1% | 59.3% | 91.0% | **78.7%** | 36.7% |

- **Gain:** 21.2 points on average (95% bootstrap CI 18.7 to 23.5).
- **Still not hands-off:** only 36.7% of receipts had all four fields right, so a person still needs to check. Address is the weakest field.

**Damaged scans** (the first 100 test receipts, vision model only)

| Scan | Total | Address | Average |
|---|---|---|---|
| Original | 92% | 51% | 78.5% |
| Rotated 4 degrees | 79% | 38% | 69.3% |
| Blurred | 91% | 36% | 70.8% |
| Low resolution | 89% | 34% | 66.5% |
| Heavy JPEG compression | 92% | 44% | 76.5% |

## Service
`docextract/service.py` is a FastAPI service with OCR, vision and combined modes, health checks and Prometheus metrics. In October 2026 an AWS CodeBuild job tested it, built the image and deployed it to a temporary Amazon EKS cluster. In OCR mode it answered 40 of 40 requests during a rolling restart. The cluster was then deleted, so nothing is running now.

## Limitations
- One vision model was tested. The predictions are from October 4, 2026 and are saved in `results/vlm`.
- Receipts are mostly Malaysian shops in English, so results may differ on other documents.
- The OCR service was slow on the small test cluster: half of requests took over 4.2 seconds.
- `scripts/run_ocr.py` and `scripts/evaluate.py` were rewritten in December 2026 because the originals were lost. They use the original scoring code (`docextract/metrics.py`) and reproduce the vision scores exactly. The OCR rerun scored 57.5% on average; the October run scored 57.7%.

## Run
```bash
pip install -r requirements.txt && pip install --no-deps rapidocr_onnxruntime==1.2.3
git clone --depth 1 https://github.com/zzzDavid/ICDAR-2019-SROIE.git sroie
PYTHONPATH=. python scripts/run_ocr.py
PYTHONPATH=. python scripts/evaluate.py
PYTHONPATH=. pytest -q tests
```
