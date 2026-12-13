from __future__ import annotations

import anthropic
from pydantic import ValidationError

from maude_complaint_rag.llm.base import LLMError, T


class AnthropicClient:
    def __init__(self, model="claude-haiku-5-5", max_tokens=1000):
        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic()
        self.input_tokens = 0
        self.output_tokens = 0

    def generate(self, system, user, schema):
        try:
            resp = self.client.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_format=schema,
            )
        except (anthropic.APIError, ValidationError) as e:
            raise LLMError(str(e)) from e

        self.input_tokens += resp.usage.input_tokens
        self.output_tokens += resp.usage.output_tokens
        if resp.parsed_output is None:
            raise LLMError(f"no parsed output (stop_reason={resp.stop_reason})")
        return resp.parsed_output