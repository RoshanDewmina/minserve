"""minserve: a small LLM serving engine, written to be read.

Milestone map (see DESIGN.md):
  M0  model.py, kv_cache.ContiguousKVCache, naive.generate   one request, contiguous cache
  M1  block_manager.py, kv_cache.PagedKVCache                paged KV cache
  M2  scheduler.py, engine.py                                continuous batching
"""
