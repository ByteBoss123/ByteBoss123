"""Download the Olist CSVs (Kaggle: olistbr/marketing-funnel-olist, olistbr/brazilian-ecommerce) from a
GitHub mirror and stop if any file differs from the one the results were built on."""
import hashlib, io, urllib.request, zipfile
from pathlib import Path
B = "https://raw.githubusercontent.com/rbizoi/Spark-developper-pour-le-Big-Data/master/donnees/brazilian_e-commerce/"
SHA = {
    "olist_closed_deals_dataset.csv": "1433f402d8fff00ca167579de641d9525f6e846368958c166f699ef1b0c31f3d",
    "olist_marketing_qualified_leads_dataset.csv": "5537753b7549ce4068e52e2402c29f2773c5375fc0575520ae8f3f301f666573",
    "olist_order_items_dataset.csv": "0bc4d068c4fe38cbb01bd90e8746e3c613fe7b4baef75fab7b0e329701c3e279",
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
}
out = Path(__file__).parent / "raw"; out.mkdir(exist_ok=True)
for name, sha in SHA.items():
    zipped = "order" in name
    data = urllib.request.urlopen(B + (name[:-4] + ".zip" if zipped else name), timeout=120).read()
    if zipped:
        data = zipfile.ZipFile(io.BytesIO(data)).read(name)
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"checksum mismatch: {name}")
    (out / name).write_bytes(data); print("ok", name)
