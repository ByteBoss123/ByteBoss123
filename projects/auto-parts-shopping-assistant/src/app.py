"""GET / is a small chat page. POST /chat {"session": "...", "message": "..."}; sessions keep their own memory.
POST /feedback records a thumbs up or down. GET /stats shows the usage counts."""
import pathlib
import threading
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
import usage
from agent import build_graph, say
app = FastAPI(title="Auto parts shopping assistant"); graph = build_graph()
PAGE = (pathlib.Path(__file__).parent / "page.html").read_text(encoding="utf-8")
lock = threading.Lock()  # one local model, so one reply at a time
class Msg(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=500)
class Vote(BaseModel):
    session: str = Field(min_length=1, max_length=64)
    helpful: bool
@app.get("/", response_class=HTMLResponse)
def home(): return PAGE
@app.get("/stats")
def stats(): return usage.summary()
@app.post("/feedback")
def feedback(v: Vote): usage.vote(v.session, v.helpful); return {"ok": True}
@app.post("/chat")
def chat(m: Msg):
    with lock: s = say(graph, m.session, m.message)
    usage.message(m.session, s["intent"])
    shown = s["intent"] != "off_topic"
    return {"reply": s["reply"], "intent": s["intent"], "products": [{"id": h["id"], "title": h["title"], "listing_names_vehicle": h["fits"]} for h in s.get("hits", [])] if shown else []}
