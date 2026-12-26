"""Local open LLM (Qwen2.5-3B-Instruct, 4-bit) through llama.cpp. No API key or paid service."""
import json, os
from llama_cpp import Llama
_m = None
def model():
    global _m
    _m = _m or Llama(os.environ.get("LLM_GGUF", "dl/qwen3b.gguf"), n_ctx=2048, n_threads=os.cpu_count(), seed=7, verbose=False)
    return _m
def chat(system, user, max_tokens=200, schema=None):
    r = model().create_chat_completion([{"role": "system", "content": system}, {"role": "user", "content": user}], temperature=0, max_tokens=max_tokens,
        response_format={"type": "json_object", "schema": schema} if schema else None)["choices"][0]["message"]["content"].strip()
    return json.loads(r) if schema else r
