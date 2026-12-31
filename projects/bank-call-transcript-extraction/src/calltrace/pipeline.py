"""LangGraph workflow: retrieve (LlamaIndex) -> extract (open LLM) -> check -> accept | repair | human review.
Repair swaps in a pattern-based value for a field that failed its check, then checks again.
Every step is a Weave op, so each decision can be traced afterwards."""
import json
from typing import TypedDict
import numpy as np, onnxruntime as ort, weave
from llama_cpp import Llama, LlamaGrammar
from tokenizers import Tokenizer
from llama_index.core import VectorStoreIndex, load_index_from_storage, StorageContext
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.schema import TextNode
from langgraph.graph import StateGraph, START, END
from .data import SCHEMA
from .values import said, norm

SYSTEM = ("You read phone calls between a bank agent and a caller. The transcript was made by a machine and has mistakes. "
  "Reply with JSON only: {\"reason\": ..., \"fields\": {...}}. Write spoken numbers as digits. Times look like 8:15 AM. "
  "Addresses look like 605 First Street, Forest Ranch, Oregon, 35734. If the agent and caller differ, use the final confirmed value. "
  "Use an empty string if a value was not said.\nReasons and their fields:\n"
  + "\n".join(f"- {r}: {', '.join(f) or 'no fields'}" for r, f in SCHEMA.items()))

def _grammar():
    s = lambda x: json.dumps(json.dumps(x))
    alts = []
    for r, f in SCHEMA.items():
        body = ' ", " '.join(f'{s(k)} ": " str' for k in f)
        alts.append(f'"{{" {s("reason")} ": " {s(r)} ", " {s("fields")} ": {{" {body} "}}}}"')
    return "root ::= " + " | ".join(alts) + '\nstr ::= "\\"" [^"\\\\\\n]{0,80} "\\""'

class MiniLM(BaseEmbedding):
    _s: object = None; _t: object = None
    def __init__(self, d, **k):
        super().__init__(model_name="all-MiniLM-L6-v2", **k)
        self._s = ort.InferenceSession(f"{d}/minilm.onnx")
        cfg = json.load(open(f"{d}/tokenizer.json")); cfg["padding"] = cfg["truncation"] = None
        self._t = Tokenizer.from_str(json.dumps(cfg))
    def _get_text_embedding(self, text):
        e = self._t.encode(text); ids = np.array([e.ids[:255] + e.ids[-1:] if len(e.ids) > 256 else e.ids], dtype=np.int64); mask = np.ones_like(ids)
        h = self._s.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0][0].mean(0)
        return (h / np.linalg.norm(h)).tolist()
    def _get_query_embedding(self, q): return self._get_text_embedding(q)
    async def _aget_query_embedding(self, q): return self._get_text_embedding(q)

class State(TypedDict, total=False):
    call_id: str; text: str; examples: list; draft: dict; first: dict; problems: list; tries: int; route: str

class Pipeline:
    def __init__(self, dl, train, rules, k=3):
        self.rules = rules
        self.llm = Llama(f"{dl}/q15.gguf", n_ctx=4096, n_threads=2, verbose=False, seed=0)
        self.g = LlamaGrammar.from_string(_grammar(), verbose=False)
        nodes = [TextNode(id_=c["id"], text=c["asr"], metadata={"answer": json.dumps({"reason": c["reason"], "fields": c["fields"]})},
                          excluded_embed_metadata_keys=["answer"]) for c in train]
        self.ret = VectorStoreIndex(nodes, embed_model=MiniLM(dl)).as_retriever(similarity_top_k=k)
        b = StateGraph(State)
        b.add_node("retrieve", self.retrieve); b.add_node("extract", self.extract); b.add_node("check", self.check); b.add_node("repair", self.repair)
        b.add_node("accept", lambda s: {"route": "accept"}); b.add_node("review", lambda s: {"route": "review"})
        b.add_edge(START, "retrieve"); b.add_edge("retrieve", "extract"); b.add_edge("extract", "check"); b.add_edge("repair", "check")
        b.add_conditional_edges("check", lambda s: "accept" if not s["problems"] else "repair" if s["tries"] < 2 else "review")
        b.add_edge("accept", END); b.add_edge("review", END)
        self.graph = b.compile()

    def ask(self, text, examples=()):
        msgs = [{"role": "system", "content": SYSTEM}]
        for t, a in examples: msgs += [{"role": "user", "content": t}, {"role": "assistant", "content": a}]
        msgs.append({"role": "user", "content": text})
        o = self.llm.create_chat_completion(msgs, grammar=self.g, temperature=0, max_tokens=160)
        try: return json.loads(o["choices"][0]["message"]["content"])
        except json.JSONDecodeError: return {"reason": "", "fields": {}}

    def retrieve(self, s): return {"examples": trace_retrieve(self.ret, s["text"]), "tries": 0, "problems": []}
    def extract(self, s):
        d = trace_extract(self.ask, s["text"], s["examples"])
        return {"draft": d, "first": s.get("first") or d, "tries": s["tries"] + 1}
    def repair(self, s): return {"draft": trace_repair(self.rules, s["draft"], s["text"]), "tries": s["tries"] + 1}
    def check(self, s): return {"problems": trace_check(s["draft"], s["text"])}

    def run(self, call_id, text): return trace_call(self.graph, call_id, text)

@weave.op(name="retrieve_similar_calls", postprocess_inputs=lambda i: {"text": i["text"]})
def trace_retrieve(ret, text): return [(n.node.text, n.node.metadata["answer"]) for n in ret.retrieve(text)][::-1]

@weave.op(name="extract", postprocess_inputs=lambda i: {"text": i["text"]})
def trace_extract(ask, text, examples): return ask(text, examples)

@weave.op(name="repair", postprocess_inputs=lambda i: {k: i[k] for k in ("draft", "text")})
def trace_repair(rules, draft, text):
    alt = rules(text)
    if alt["reason"] != draft.get("reason"): return draft
    kinds = SCHEMA[draft["reason"]]
    return {"reason": draft["reason"], "fields": {k: v if said(kinds[k], v, text) else alt["fields"][k] for k, v in draft["fields"].items()}}

@weave.op(name="check")
def trace_check(draft, text):
    want = SCHEMA.get(draft.get("reason"), None)
    if want is None: return ["no valid call reason"]
    f = draft["fields"]
    p = [f"{k} '{f.get(k, '')}' was not found in the call" for k, kind in want.items() if not said(kind, f.get(k), text)]
    if draft["reason"] == "transfer money" and norm("account", f["transfer source account"]) == norm("account", f["transfer destination account"]):
        p.append("source and destination accounts are the same")
    return p

@weave.op(name="handle_call", postprocess_inputs=lambda i: {k: i[k] for k in ("call_id", "text")})
def trace_call(graph, call_id, text):
    s = graph.invoke({"call_id": call_id, "text": text})
    return {k: s[k] for k in ("draft", "first", "problems", "tries", "route")}
