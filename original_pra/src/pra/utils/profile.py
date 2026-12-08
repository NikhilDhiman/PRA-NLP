"""Opt-in JSONL instrumentation; some events contain prompts and generated text."""
import contextlib
import json
import os
import threading
import time

_lock = threading.Lock()
_context = threading.local()

@contextlib.contextmanager
def context(**values):
    previous = getattr(_context, "values", {})
    _context.values = {**previous, **values}
    try:
        yield
    finally:
        _context.values = previous

def enabled():
    return bool(os.environ.get('PRA_PROFILE_JSONL'))

def record(event, **values):
    path = os.environ.get('PRA_PROFILE_JSONL')
    if not path:
        return
    entry = {'event': event, 'monotonic_seconds': time.monotonic(), **getattr(_context, 'values', {}), **values}
    with _lock, open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
