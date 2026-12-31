"""Baseline: a trained call-reason classifier plus hand-written patterns."""
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from .data import SCHEMA
from .values import runs, DAYS

class Rules:
    def fit(self, train):
        self.m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), LogisticRegression(max_iter=2000))
        self.m.fit([c["asr"] for c in train], [c["reason"] for c in train]); return self
    def __call__(self, text):
        reason, low, rs, f = self.m.predict([text])[0], text.lower(), runs(text), {}
        for k, kind in SCHEMA[reason].items():
            v = ""
            if kind == "amount": v = next((r for r in reversed(rs) if 2 <= len(r) <= 3), "")
            elif kind == "phone": v = next((d for d in ("".join(runs(t)) for t in reversed(text.split("\n"))) if len(d) == 10), "")
            elif kind == "day": v = next((d for d in re.findall(r"[a-z]+", low)[::-1] if d in DAYS), "")
            elif kind == "card": v = (re.findall(r"credit|debit", low) or [""])[-1]
            elif kind == "company": v = "Smart Electric" if "smart" in low or "electric" in low else "Fossil Gas"
            elif kind == "account":
                a = re.findall(r"savings|checking", low); v = a[-1] if a else ""
                if "source" in k: v = a[-2] if len(a) > 1 else ""
            elif kind == "time":
                r = next((r for r in reversed(rs) if 1 <= len(r) <= 4), "")
                if r: v = (r if len(r) < 3 else r[:-2] + ":" + r[-2:]) + (" pm" if re.search(r"\bp ?m\b", low) else " am")
            elif kind == "address":
                n = [r for r in rs if len(r) == 3]; z = [r for r in rs if len(r) == 5]
                g = lambda a, b: a if a in low else b
                v = f"{n[0] if n else ''} {g('main', 'first')} street {g('forest ranch', 'harper valley')} {g('oregon', 'california')} {z[-1] if z else ''}"
            f[k] = v
        return {"reason": reason, "fields": f}
