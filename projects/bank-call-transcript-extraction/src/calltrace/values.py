"""Turn spoken numbers into digits, normalise values, and check a value was really said."""
import re
ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen".split())}
ONES["oh"] = ONES["o"] = 0
TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()

def _digits(run):
    """'one thirty five' -> '135'; 'one hundred and six' -> '106'; 'eight eight three' -> '883'."""
    out, i = "", 0
    while i < len(run):
        w = run[i]
        if w.isdigit(): out += w; i += 1; continue
        if i + 1 < len(run) and run[i + 1] == "hundred":
            v = (1 if w == "a" else ONES.get(w, 1)) * 100; i += 2
            if i < len(run) and run[i] == "and": i += 1
            if i < len(run) and run[i] in TENS:
                v += TENS[run[i]]; i += 1
                if i < len(run) and 0 < ONES.get(run[i], 0) < 10: v += ONES[run[i]]; i += 1
            elif i < len(run) and run[i] in ONES: v += ONES[run[i]]; i += 1
            out += str(v); continue
        if w in TENS:
            v = TENS[w]; i += 1
            if i < len(run) and 0 < ONES.get(run[i], 0) < 10: v += ONES[run[i]]; i += 1
            out += str(v); continue
        if w in ONES: out += str(ONES[w])
        i += 1
    return out

def runs(text):
    out, cur = [], []
    toks = re.findall(r"[a-z]+|\d+", re.sub(r"(agent|caller):", " | ", text.lower()).replace("|", " stop "))
    for j, w in enumerate(toks + ["stop"]):
        nxt = toks[j + 1] if j + 1 < len(toks) else ""
        if w in ONES or w in TENS or w == "hundred" or w.isdigit() or (w == "a" and nxt == "hundred") or (w == "and" and cur and cur[-1] == "hundred"):
            cur.append(w)
        elif cur:
            out.append(_digits(cur)); cur = []
    return [r for r in out if r]

def norm(kind, v):
    v = str(v or "").lower().strip()
    if kind == "amount": return re.sub(r"\.0+$", "", re.sub(r"[^\d.]", "", v)).lstrip("0")
    if kind == "phone": return re.sub(r"\D", "", v)
    if kind == "time":
        m = re.search(r"(\d{1,2})(?::(\d\d))?\s*([ap])", v.replace(".", ""))
        return f"{int(m[1])}:{m[2] or '00'} {m[3]}m" if m else ""
    v = re.sub(r"[^a-z0-9 ]", " ", v)
    if kind == "address": v = re.sub(r"\bst\b", "street", v)
    if kind == "company": return "smart" if "smart" in v else "fossil" if "fossil" in v else v
    if kind in ("account", "card"): v = re.sub(r"\b(account|card)\b", "", v)
    return " ".join(v.split())

def said(kind, v, text):
    """True if the transcript contains evidence for the value."""
    n, low, rs = norm(kind, v), text.lower(), runs(text)
    if not n: return False
    if kind == "amount": return n in rs
    if kind == "phone": return len(n) == 10 and any(n in "".join(runs(t)) for t in text.split("\n"))
    if kind == "time":
        h, m = re.match(r"(\d+):(\d\d)", n).groups()
        return any(r in ({h} if m == "00" else {h + m}) for r in rs)
    if kind == "address":
        nums = re.findall(r"\d+", n); words = re.findall(r"[a-z]+", n)
        return len(nums) == 2 and len(nums[1]) == 5 and all(x in "".join(rs) for x in nums) and all(w in low for w in words)
    return all(w in low for w in n.split())
