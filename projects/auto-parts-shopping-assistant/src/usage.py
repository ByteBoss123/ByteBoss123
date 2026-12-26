"""Usage counts for the public demo. Stores hashed session ids, daily totals and votes, never message text.

Counts live in USAGE_FILE. If USAGE_REPO (a private Hugging Face dataset) and HF_TOKEN are set, they are also saved
there, because a free Space loses its disk on restart. A session is one browser tab, so sessions are not unique people."""
import datetime, hashlib, json, os, pathlib, threading
FILE = pathlib.Path(os.environ.get("USAGE_FILE", "usage.json")); REPO, TOKEN = os.environ.get("USAGE_REPO"), os.environ.get("HF_TOKEN")
_lock = threading.Lock(); _data = None; _dirty = False
def _load():
    global _data
    if _data is None:
        if REPO and TOKEN and not FILE.exists():
            from huggingface_hub import hf_hub_download
            from huggingface_hub.errors import EntryNotFoundError
            try: FILE.write_bytes(pathlib.Path(hf_hub_download(REPO, "usage.json", repo_type="dataset", token=TOKEN)).read_bytes())
            except EntryNotFoundError: pass  # first run
        _data = json.loads(FILE.read_text()) if FILE.exists() else {"sessions": {}, "days": {}, "intents": {}, "votes": {}}
    return _data
def _save():
    global _dirty
    FILE.write_text(json.dumps(_data)); _dirty = True
_id = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]
def message(session, intent):
    with _lock:
        d = _load(); k = _id(session); day = datetime.date.today().isoformat()
        d["sessions"][k] = d["sessions"].get(k, 0) + 1; d["days"][day] = d["days"].get(day, 0) + 1; d["intents"][intent] = d["intents"].get(intent, 0) + 1; _save()
def vote(session, helpful):
    """One vote per session that sent a message; a later vote replaces the earlier one."""
    with _lock:
        d = _load(); k = _id(session)
        if k in d["sessions"]: d["votes"][k] = bool(helpful); _save()
def summary():
    with _lock:
        d = _load(); v = list(d["votes"].values())
        return {"sessions": len(d["sessions"]), "messages": sum(d["sessions"].values()), "follow_up_sessions": sum(n > 1 for n in d["sessions"].values()),
                "thumbs_up": sum(v), "thumbs_down": len(v) - sum(v), "by_day": d["days"], "by_intent": d["intents"]}
def sync():
    """Copy the counts to the private dataset if anything changed."""
    global _dirty
    if not (REPO and TOKEN): return
    with _lock:
        if not _dirty: return
        body = json.dumps(_data).encode(); _dirty = False
    try:
        from huggingface_hub import HfApi
        HfApi(token=TOKEN).upload_file(path_or_fileobj=body, path_in_repo="usage.json", repo_id=REPO, repo_type="dataset", commit_message="Update usage counts")
    except Exception as e:
        _dirty = True; print("usage sync failed:", type(e).__name__, flush=True)
def _loop():
    while True: threading.Event().wait(300); sync()
if REPO and TOKEN: threading.Thread(target=_loop, daemon=True).start()
