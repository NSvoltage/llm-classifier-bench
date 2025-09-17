"""
LiteLLM adapter for unified access to 100+ LLM providers.
Supports OpenAI, Anthropic, Bedrock, OpenRouter, Ollama, etc.
"""
import os
import time
import json
from typing import List, Optional, Dict, Any
from core.types import ModelOutput
from core.interfaces import ModelAdapter

class LiteLLMAdapter(ModelAdapter):
    """Universal adapter using LiteLLM for 100+ model providers."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 128,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize LiteLLM adapter.

        Args:
            model: Model name (e.g., "gpt-4o-mini", "claude-3-5-haiku-20241022",
                   "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
                   "openrouter/meta-llama/llama-3.1-8b-instruct")
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            api_key: API key (if not in env vars)
            api_base: Custom API base URL
            system_prompt: Optional system prompt
            **kwargs: Additional LiteLLM parameters
        """
        self.model_id = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.api_key = api_key
        self.api_base = api_base
        self.extra_params = kwargs

        # Initialize LiteLLM
        try:
            import litellm
            self.litellm = litellm

            # Configure LiteLLM settings
            if api_key:
                os.environ[f"{self._get_provider_key()}_API_KEY"] = api_key
            if api_base:
                self.litellm.api_base = api_base

            # Enable cost tracking
            self.litellm.success_callback = ["langfuse"]  # Optional: add logging

        except ImportError:
            raise ImportError(
                "Please install litellm: pip install litellm\n"
                "LiteLLM provides unified access to 100+ LLM providers"
            )

    def _get_provider_key(self) -> str:
        """Get the provider key for environment variables."""
        model_lower = self.model_id.lower()

        if "gpt" in model_lower or "openai" in model_lower:
            return "OPENAI"
        elif "claude" in model_lower or "anthropic" in model_lower:
            return "ANTHROPIC"
        elif "bedrock" in model_lower:
            return "AWS_ACCESS"
        elif "openrouter" in model_lower:
            return "OPENROUTER"
        elif "together" in model_lower:
            return "TOGETHER"
        elif "replicate" in model_lower:
            return "REPLICATE"
        else:
            return "API"

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        """Predict labels for a batch of prompts."""
        outputs = []

        for prompt in prompts:
            t0 = time.time()

            # Prepare messages
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})

            # Add JSON instruction to prompt
            json_prompt = prompt + "\n\nRespond with valid JSON only."
            messages.append({"role": "user", "content": json_prompt})

            try:
                # Call LiteLLM
                response = self.litellm.completion(
                    model=self.model_id,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format={"type": "json_object"} if "gpt" in self.model_id.lower() else None,
                    **self.extra_params
                )

                # Extract content
                content = response.choices[0].message.content

                # Debug: print actual model response
                print(f"   📝 Model response: {content[:200]}{'...' if len(content) > 200 else ''}")

                # Parse JSON response
                try:
                    # Handle potential markdown code blocks
                    json_str = content
                    if "```json" in content:
                        json_str = content.split("```json")[1].split("```")[0].strip()
                    elif "```" in content:
                        json_str = content.split("```")[1].split("```")[0].strip()

                    result = json.loads(json_str)
                    print(f"   ✅ Parsed JSON: {result}")
                except (json.JSONDecodeError, IndexError) as e:
                    print(f"   ❌ JSON parsing failed: {e}")
                    print(f"   📄 Raw content: {content}")
                    # Fallback for non-JSON responses
                    result = {
                        "label": "unknown",
                        "scores": {"unknown": 1.0},  # Provide default score
                        "rationale_text": content,
                        "evidence_spans": None
                    }

                # Extract fields with defaults
                label = result.get("label", "unknown")
                scores = result.get("scores", {"unknown": 1.0})  # Provide default score
                rationale = result.get("rationale_text", None)
                evidence = result.get("evidence_spans", None)

                # Get token usage from response
                usage = response.usage
                tokens_in = usage.prompt_tokens if usage else len(json_prompt.split())
                tokens_out = usage.completion_tokens if usage else len(content.split())

                # Calculate cost using LiteLLM's cost tracking
                try:
                    cost = self.litellm.completion_cost(completion_response=response)
                except:
                    cost = 0.0

                latency_ms = int((time.time() - t0) * 1000)

                output = ModelOutput(
                    label=label,
                    scores=scores,
                    rationale_text=rationale,
                    evidence_spans=evidence,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms
                )

                # Add cost info to output (extend the dataclass)
                output.cost_usd = cost
                outputs.append(output)

            except Exception as e:
                # Handle API errors
                outputs.append(ModelOutput(
                    label="error",
                    scores={"error": 1.0},  # Provide default score
                    rationale_text=f"Error: {str(e)}",
                    evidence_spans=None,
                    tokens_in=len(prompt.split()),
                    tokens_out=0,
                    latency_ms=int((time.time() - t0) * 1000)
                ))

        return outputs

# Convenience classes for popular providers
class BedrockAdapter(LiteLLMAdapter):
    """AWS Bedrock adapter."""
    def __init__(self, model_name: str = "anthropic.claude-3-haiku-20240307-v1:0", **kwargs):
        super().__init__(model=f"bedrock/{model_name}", **kwargs)

class OpenRouterAdapter(LiteLLMAdapter):
    """OpenRouter adapter for accessing many models."""
    def __init__(self, model_name: str = "meta-llama/llama-3.1-8b-instruct", **kwargs):
        super().__init__(model=f"openrouter/{model_name}", **kwargs)

class TogetherAdapter(LiteLLMAdapter):
    """Together AI adapter."""
    def __init__(self, model_name: str = "meta-llama/Llama-3-8b-chat-hf", **kwargs):
        super().__init__(model=f"together_ai/{model_name}", **kwargs)