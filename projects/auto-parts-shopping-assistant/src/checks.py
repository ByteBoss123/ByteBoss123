"""Rule checks that generated product copy only states facts found in the source listing."""
import re
RISKY = ["warranty", "guarantee", "lifetime", "oem", "certif", "dot approved", "waterproof", "universal", "free shipping", "money back", "made in",
         "stainless", "ceramic", "aluminum", "leather", "led", "rust", "noise", "direct fit", "no drilling", "hardware included", "discount", "sale"]
norm = lambda s: re.sub(r"[^a-z0-9.]+", " ", s.lower())
def numbers(s): return {n.rstrip(".").lstrip("0") or "0" for n in re.findall(r"\d[\d.]*", s.replace(",", ""))}
def expand(src):
    """Numbers in the source, plus every year inside a stated range such as 2010-2015."""
    n = numbers(src)
    for a, b in re.findall(r"\b((?:19|20)\d\d)\s*(?:-|–|to|through)\s*((?:19|20)\d\d)\b", src):
        if 0 <= int(b) - int(a) <= 40: n |= {str(y) for y in range(int(a), int(b) + 1)}
    return n
def year_ranges(s):
    r = set(re.findall(r"\b((?:19|20)\d\d|\d\d)\s*(?:-|–|to|thru|through)\s*((?:19|20)\d\d|\d\d)\b", s))
    return {(_yr(a), _yr(b)) for a, b in r if _yr(a) <= _yr(b) and _yr(b) - _yr(a) <= 40}
def unsupported(copy, source):
    s = f" {norm(source)} "; c = f" {norm(copy)} "
    bad = [f"number {n}" for n in sorted(numbers(copy) - expand(source))]
    bad += [f"claim '{w}'" for w in RISKY if re.search(rf"\b{re.escape(w)}", c) and not re.search(rf"\b{re.escape(w)}", s)]
    # When years differ by model, one short sentence cannot carry them safely; round 1 showed them being merged.
    if len(year_ranges(source)) > 1 and re.search(r"\b(?:19|20)\d\d\b", copy): bad.append("all model years (they differ by model in this listing)")
    return bad

# --- fitment: does the listing itself name this vehicle and year? ---
MAKES = "acura audi bmw buick cadillac chevrolet chevy chrysler dodge fiat ford gmc honda hyundai infiniti jaguar jeep kia lexus lincoln mazda mercedes mercury mini mitsubishi nissan pontiac porsche ram saturn scion subaru tesla toyota volkswagen vw volvo".split()
def _yr(y): y = int(y); return y if y > 99 else (2000 + y if y <= 30 else 1900 + y)
def years(text):
    out = set()
    for a, b in re.findall(r"\b((?:19|20)\d\d|\d\d)\s*(?:-|–|to|thru|through)\s*((?:19|20)\d\d|\d\d)\b", text):
        a, b = sorted((_yr(a), _yr(b)))
        if b - a <= 40: out |= set(range(a, b + 1))
    return out | {int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", text)}
def parse_vehicle(v):
    y = re.search(r"\b((?:19|20)\d\d)\b|^'?(\d\d)\b", v); words = re.findall(r"[a-z0-9-]+", v.lower())
    model = [w for w in words if w not in MAKES and not re.fullmatch(r"(?:19|20)?\d\d", w)]
    if not model: model = [w for w in words if w in MAKES][-1:]  # e.g. "2003 Dodge Ram", where Ram is also a make
    return (_yr(y[1] or y[2]) if y else None), model
def same_vehicle(v, message):
    """The model may write '04' as '2004'; accept that, but nothing the shopper didn't type."""
    year, _ = parse_vehicle(v); said = re.findall(r"[a-z0-9-]+", message.lower())
    typed = {_yr(w) for w in said if re.fullmatch(r"(?:19|20)?\d\d", w)}
    return all(w in said for w in re.findall(r"[a-z0-9-]+", v.lower()) if not re.fullmatch(r"(?:19|20)\d\d", w)) and (year is None or year in typed)
def fits(listing, vehicle):
    """True only if one phrase of the listing names the model and a year range covering the vehicle's year."""
    year, model = parse_vehicle(vehicle)
    if not year or not model: return False
    key = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower())
    for seg in re.split(r"[,;|/\n()]|\. |&| and ", listing):
        if all(re.search(rf"\b{re.escape(key(m))}\b", key(seg)) for m in model) and year in years(seg): return True
    return False
CLAIM = re.compile(r"\b(suitable|fits?|compatible|designed for|made for|works? (?:with|for)|specifically for|(?:right|correct|perfect|ideal|best|recommended)\b.*\bfor)\b", re.I)
def false_promises(reply, vehicle, fit_flags):
    """Sentences that promise fit for the shopper's vehicle when the product they cite (or, with no citation, any
    product shown) has a listing that doesn't name it. Sentences that hedge ('confirm', 'not', 'may') are fine."""
    _, model = parse_vehicle(vehicle); bad = []
    for sent in re.split(r"(?<=[.!?])\s+", reply):
        if re.search(r"\b(confirm|check|verify|may|might|not|doesn't|if|NO)\b", sent): continue
        if not (CLAIM.search(sent) and (re.search(r"\byour\b", sent, re.I) or any(re.search(rf"\b{re.escape(m)}\b", sent.lower()) for m in model))): continue
        cited = [int(n) - 1 for n in re.findall(r"\[(\d)\]", sent)]
        if any(n >= len(fit_flags) or not fit_flags[n] for n in cited) if cited else not any(fit_flags): bad.append(sent)
    return bad

def is_part(title, product):
    """Every main word of the requested part appears in the title (plurals ignored, text after 'without'/'not' skipped)."""
    stem = lambda t: {re.sub(r"s$", "", w) for w in re.findall(r"[a-z0-9]+", t.lower())}
    want = stem(re.split(r"\b(?:without|not|no|with|for)\b", (product or "").lower())[0]) - {"a", "the", "of", "and", "set", "front", "rear", "left", "right", "driver", "passenger", "side", "new"}
    return bool(want) and want <= stem(title)
