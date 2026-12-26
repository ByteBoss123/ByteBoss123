"""Conversational shopping assistant as a LangGraph state machine.

understand -> retrieve -> answer            shopping questions, with memory across turns
           -> write_copy <-> check_copy     product copy, revised until every checked fact is in the listing
           -> refuse                        anything that is not about auto parts
"""
import re
from typing import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from checks import false_promises, fits, is_part, same_vehicle, unsupported
from llm import chat
from search import known_brands, search
SCHEMA = {"type": "object", "properties": {"intent": {"type": "string", "enum": ["shop", "write_copy", "off_topic"]}, "product": {"type": "string"},
          "brand": {"type": "string"}, "vehicle": {"type": "string"}}, "required": ["intent", "product", "brand", "vehicle"]}
UNDERSTAND = """You route messages for an online store that sells only car and truck parts and accessories.
Return JSON. intent: "shop" to find or narrow down car parts or car accessories; "write_copy" to write a product description; "off_topic" for anything else, including products that are not for a car or truck.
product: the part named in the message, in the shopper's words. brand: the parts brand, if named. vehicle: year, make and model, if named. Use "" for anything the message does not name.
Examples:
"I need brake pads for my 2012 Honda Civic" -> {"intent":"shop","product":"brake pads","brand":"","vehicle":"2012 Honda Civic"}
"only Bosch please" -> {"intent":"shop","product":"","brand":"Bosch","vehicle":""}
"do you sell running shoes" -> {"intent":"off_topic","product":"","brand":"","vehicle":""}
"write a description for the first one" -> {"intent":"write_copy","product":"","brand":"","vehicle":""}"""
ANSWER = "You are a parts store assistant. In at most 3 short sentences, recommend from the numbered products only, citing them like [1]. Never state a fact that is not listed. If a product is marked NO, say its listing does not name the shopper's vehicle. Tell the shopper to confirm fit for their vehicle."
COPY = "Write a product description for an online auto parts store: one sentence, then 3 short bullet points. Use only facts in the listing. Do not add numbers, materials, warranties or fitment that the listing does not state."

class State(TypedDict, total=False):
    message: str; intent: str; product: str; brand: str; vehicle: str; hits: list; reply: str; draft: str; problems: list; tries: int; first_problems: list

def find_brand(message):
    """Longest catalog brand written out in the message."""
    m = f" {message.lower()} "
    hit = [b for b in known_brands() if re.search(rf"(?<!\w){re.escape(b.lower())}(?!\w)", m)]
    return max(hit, key=len, default="")
def understand(s):
    u = chat(UNDERSTAND, s["message"], 80, SCHEMA); new = {"intent": u["intent"], "tries": 0, "problems": []}
    said = s["message"].lower()
    named = {k: u[k].strip() for k in ("product", "brand", "vehicle") if u[k].strip() and u[k].strip().lower() in said}
    if u["vehicle"].strip() and same_vehicle(u["vehicle"], s["message"]): named["vehicle"] = u["vehicle"].strip()
    b = find_brand(s["message"])
    if b and (named.get("product", "").lower() in b.lower() or (s.get("product") and "product" not in named)):
        # the model sometimes files a brand under "product", or misses it; the catalog's own brand list settles it
        named.pop("product", None); named["brand"] = b
        if s.get("product") and new["intent"] == "off_topic": new["intent"] = "shop"
    if new["intent"] == "shop":
        if "product" in named:  # a new part starts a new search; the vehicle is remembered
            new.update(product=named["product"], brand=named.get("brand", ""))
        elif not s.get("product") and "brand" not in named and "vehicle" not in named: new["product"] = s["message"]
        if "brand" in named: new["brand"] = named["brand"]
        if "vehicle" in named: new["vehicle"] = named["vehicle"]
    return new
def retrieve(s):
    q = " ".join(x for x in (s.get("vehicle"), s.get("product")) if x) or s["message"]
    hits = search(q, k=15, w=6, brand=s.get("brand") or None)
    if not hits and s.get("brand"): hits = search(f"{s['brand']} {q}", k=15, w=6)
    for h in hits: h["fits"] = bool(s.get("vehicle")) and fits(listing(h), s["vehicle"])
    # listings that name the shopper's vehicle go first, but only if the title is for the part they asked for
    hits.sort(key=lambda h: not (h["fits"] and is_part(h["title"], s.get("product"))))
    return {"hits": [{k: h[k] for k in ("id", "title", "brand", "bullets", "description", "fits")} for h in hits[:3]]}
def answer(s):
    if not s["hits"]: return {"reply": "I couldn't find a match. Could you tell me the part and your vehicle's year, make and model?"}
    v = s.get("vehicle"); note = lambda h: "" if not v else (f" | listing names {v}: yes" if h["fits"] else f" | listing names {v}: NO")
    items = "\n".join(f"[{i}] {h['title'][:160]} (brand: {h['brand']}){note(h)}" for i, h in enumerate(s["hits"], 1))
    draft = chat(ANSWER, f"Shopper: {s['message']}\nProducts:\n{items}", 110)
    if v and false_promises(draft, v, [h["fits"] for h in s["hits"]]):  # never promise fit the listing doesn't state
        lines = "; ".join(f"[{i}] {h['title'][:80]} ({'listing names your vehicle' if h['fits'] else 'listing does not name your vehicle'})" for i, h in enumerate(s["hits"], 1))
        return {"draft": draft, "reply": f"Closest matches: {lines}. Please check fit for your {v} before ordering."}
    return {"draft": draft, "reply": draft}
def listing(h): return f"{h['title']}\nBrand: {h['brand']}\n{h['bullets'][:900]}"
def write_copy(s):
    if not s.get("hits"): return {"reply": "Search for a product first, then ask me to describe it.", "problems": []}
    n = re.search(r"\b(second|2|third|3)\b", s["message"].lower()); i = {"second": 1, "2": 1, "third": 2, "3": 2}.get(n[1], 0) if n else 0
    h = s["hits"][min(i, len(s["hits"]) - 1)]
    fix = f"\n\nYour last draft:\n{s['reply']}\nRemove these, they are not in the listing: {', '.join(s['problems'])}" if s.get("problems") else ""
    out = chat(COPY, "Listing:\n" + listing(h) + fix, 170); bad = unsupported(out, listing(h)); t = s.get("tries", 0) + 1
    return {"reply": out, "problems": bad, "tries": t, **({"first_problems": bad} if t == 1 else {})}
def check_copy(s):
    if s.get("problems") and s["tries"] < 3: return "revise"
    return "blocked" if s.get("problems") else "ok"
def blocked(s): return {"reply": "I couldn't write a description that stays within the listing, so this one needs a person to review it."}
def refuse(s): return {"reply": "I can only help with car and truck parts and accessories. What part are you looking for?"}

def build_graph(reply=True):
    """reply=False skips wording the answer, so retrieval can be tested on its own."""
    g = StateGraph(State)
    for n, f in dict(understand=understand, retrieve=retrieve, answer=answer, write_copy=write_copy, blocked=blocked, refuse=refuse).items(): g.add_node(n, f)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", lambda s: s["intent"], {"shop": "retrieve", "write_copy": "write_copy", "off_topic": "refuse"})
    g.add_edge("retrieve", "answer" if reply else END); g.add_conditional_edges("write_copy", check_copy, {"revise": "write_copy", "ok": END, "blocked": "blocked"})
    for n in ("answer", "blocked", "refuse"): g.add_edge(n, END)
    return g.compile(checkpointer=MemorySaver())
def say(graph, thread, text): return graph.invoke({"message": text}, {"configurable": {"thread_id": thread}})
