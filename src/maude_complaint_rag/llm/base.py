from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model call failed or returned no usable output."""

class LLMClient(Protocol):
    model: str

    def generate(self, system, user, schema) -> T: ...


class CachedLLM:
    def __init__(self, inner, cache_dir=Path("data/cache/llm")):
        self.inner = inner
        self.model = inner.model
        self.cache_dir = cache_dir
        self.hits = 0
        self.misses = 0

    def _path(self, system, user, schema):
        payload = json.dumps([self.model, system, user, schema.model_json_schema()], sort_keys=True)
        return self.cache_dir / f"{hashlib.sha256(payload.encode()).hexdigest()[:24]}.json"

    def generate(self, system, user, schema):
        path = self._path(system, user, schema)
        if path.exists():
            self.hits += 1
            return schema.model_validate_json(path.read_text())
        self.misses += 1
        out = self.inner.generate(system, user, schema)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(out.model_dump_json())
        return out


class FakeLLM:
    model = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    def generate(self, system, user, schema):
        out = self.outputs[self.calls]
        self.calls += 1
        if isinstance(out, Exception):
            raise out
        return out