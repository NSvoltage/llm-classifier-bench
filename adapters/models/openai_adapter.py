"""
OpenAI model adapter for LLM classification.
"""
import os
import time
import json
from typing import List, Optional, Dict, Any
from core.types import ModelOutput
from core.interfaces import ModelAdapter

class OpenAIAdapter(ModelAdapter):
    """Adapter for OpenAI models (GPT-3.5, GPT-4, etc.)."""

    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
        response_format: Optional[Dict] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize OpenAI adapter.

        Args:
            model_name: OpenAI model name (e.g., "gpt-3.5-turbo", "gpt-4")
            api_key: OpenAI API key (if not provided, uses OPENAI_API_KEY env var)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            response_format: Response format (e.g., {"type": "json_object"})
            system_prompt: Optional system prompt to prepend
        """
        self.model_id = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_format = response_format or {"type": "json_object"}
        self.system_prompt = system_prompt

        # Initialize OpenAI client
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("Please install openai: pip install openai")

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        """Predict labels for a batch of prompts."""
        outputs = []

        for prompt in prompts:
            t0 = time.time()

            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})

            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format=self.response_format
                )

                # Parse JSON response
                content = response.choices[0].message.content
                try:
                    result = json.loads(content)
                except json.JSONDecodeError:
                    # Fallback for non-JSON responses
                    result = {
                        "label": "unknown",
                        "scores": {},
                        "rationale_text": content,
                        "evidence_spans": None
                    }

                # Extract fields with defaults
                label = result.get("label", "unknown")
                scores = result.get("scores", {})
                rationale = result.get("rationale_text", None)
                evidence = result.get("evidence_spans", None)

                # Get token usage
                tokens_in = response.usage.prompt_tokens if response.usage else len(prompt.split())
                tokens_out = response.usage.completion_tokens if response.usage else len(content.split())

                latency_ms = int((time.time() - t0) * 1000)

                outputs.append(ModelOutput(
                    label=label,
                    scores=scores,
                    rationale_text=rationale,
                    evidence_spans=evidence,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms
                ))

            except Exception as e:
                # Handle API errors
                outputs.append(ModelOutput(
                    label="error",
                    scores={},
                    rationale_text=f"Error: {str(e)}",
                    evidence_spans=None,
                    tokens_in=len(prompt.split()),
                    tokens_out=0,
                    latency_ms=int((time.time() - t0) * 1000)
                ))

        return outputs