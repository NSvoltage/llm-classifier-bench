"""
Anthropic Claude model adapter for LLM classification.
"""
import os
import time
import json
from typing import List, Optional, Dict, Any
from core.types import ModelOutput
from core.interfaces import ModelAdapter

class AnthropicAdapter(ModelAdapter):
    """Adapter for Anthropic Claude models."""

    def __init__(
        self,
        model_name: str = "claude-3-haiku-20240307",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 128,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize Anthropic adapter.

        Args:
            model_name: Claude model name (e.g., "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307")
            api_key: Anthropic API key (if not provided, uses ANTHROPIC_API_KEY env var)
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            system_prompt: Optional system prompt
        """
        self.model_id = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

        # Initialize Anthropic client
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        """Predict labels for a batch of prompts."""
        outputs = []

        for prompt in prompts:
            t0 = time.time()

            # Add instruction for JSON output
            json_prompt = prompt + "\n\nReturn your response as valid JSON."

            try:
                message = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    system=self.system_prompt if self.system_prompt else "",
                    messages=[
                        {"role": "user", "content": json_prompt}
                    ]
                )

                # Extract content
                content = message.content[0].text if message.content else ""

                # Try to parse JSON response
                try:
                    # Extract JSON from response (might be wrapped in markdown code blocks)
                    json_str = content
                    if "```json" in content:
                        json_str = content.split("```json")[1].split("```")[0].strip()
                    elif "```" in content:
                        json_str = content.split("```")[1].split("```")[0].strip()

                    result = json.loads(json_str)
                except (json.JSONDecodeError, IndexError):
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

                # Estimate tokens (Claude doesn't directly expose token counts)
                tokens_in = len(json_prompt.split()) * 1.3  # Rough estimate
                tokens_out = len(content.split()) * 1.3

                latency_ms = int((time.time() - t0) * 1000)

                outputs.append(ModelOutput(
                    label=label,
                    scores=scores,
                    rationale_text=rationale,
                    evidence_spans=evidence,
                    tokens_in=int(tokens_in),
                    tokens_out=int(tokens_out),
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