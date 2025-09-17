"""
Unified model adapter using LiteLLM for all providers.
Replaces all individual model adapters with a single, simple interface.
"""
import os
import time
import json
import random
from typing import List, Optional, Dict, Any
from core.types import ModelOutput
from core.interfaces import ModelAdapter

class UnifiedModel(ModelAdapter):
    """
    Single model adapter that works with 100+ models via LiteLLM.

    Supports all major providers:
    - OpenAI: gpt-4o-mini, gpt-4o, gpt-3.5-turbo
    - Anthropic: claude-3-5-haiku-20241022, claude-3-5-sonnet-20241022
    - AWS Bedrock: bedrock/anthropic.claude-3-haiku-20240307-v1:0
    - OpenRouter: openrouter/meta-llama/llama-3.1-8b-instruct
    - Together AI: together_ai/Qwen/Qwen2.5-7B-Instruct
    - And 100+ more...
    """

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 512,  # Sufficient for complete JSON responses with evidence
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize unified model.

        Args:
            model_name: Any LiteLLM-supported model identifier
            temperature: Sampling temperature (0.0 = deterministic)
            max_tokens: Maximum tokens in response
            system_prompt: Optional system prompt
            **kwargs: Additional LiteLLM parameters
        """
        self.model_id = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.extra_params = kwargs

        # Initialize LiteLLM
        try:
            import litellm
            self.litellm = litellm

            # Suppress LiteLLM logging for cleaner output
            litellm.set_verbose = False

        except ImportError:
            raise ImportError(
                "LiteLLM is required for model access. Install with:\n"
                "pip install litellm\n\n"
                "LiteLLM provides unified access to 100+ models from "
                "OpenAI, Anthropic, Bedrock, OpenRouter, Together AI, and more."
            )

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        """Run predictions on a batch of prompts with retry logic."""
        outputs = []

        for prompt in prompts:
            output = self._predict_single_with_retry(prompt)
            outputs.append(output)

        return outputs

    def _predict_single_with_retry(self, prompt: str, max_retries: int = 3) -> ModelOutput:
        """Predict with exponential backoff retry for transient failures."""
        for attempt in range(max_retries + 1):
            t0 = time.time()

            try:
                # Prepare messages
                messages = []
                if self.system_prompt:
                    messages.append({"role": "system", "content": self.system_prompt})

                # Add JSON instruction for structured output
                enhanced_prompt = prompt + "\n\nRespond with valid JSON only."
                messages.append({"role": "user", "content": enhanced_prompt})

                # Call LiteLLM with unified interface
                response = self.litellm.completion(
                    model=self.model_id,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    response_format=self._get_response_format(),
                    **self.extra_params
                )

                # Extract and parse response
                content = response.choices[0].message.content
                parsed_result = self._parse_json_response(content)

                # Show clean prediction result
                label = parsed_result.get("label", "unknown")
                scores = parsed_result.get('scores', {})
                if label != "unknown" and scores:
                    confidence = max(scores.values()) if scores else 0
                    print(f"   ✅ {label} ({confidence:.1%} confidence)")
                else:
                    print(f"   ⚠️  Parsing failed - using fallback")

                # Get token usage and cost
                usage = response.usage
                tokens_in = usage.prompt_tokens if usage else self._estimate_tokens(enhanced_prompt)
                tokens_out = usage.completion_tokens if usage else self._estimate_tokens(content)

                # Calculate actual cost using LiteLLM
                try:
                    cost = self.litellm.completion_cost(completion_response=response)
                except Exception:
                    cost = 0.0

                latency_ms = int((time.time() - t0) * 1000)

                # Create output
                scores = parsed_result.get("scores", {})
                # Ensure scores are not empty for validation
                if not scores:
                    label = parsed_result.get("label", "unknown")
                    scores = {label: 1.0} if label != "unknown" else {"unknown": 1.0}

                output = ModelOutput(
                    label=parsed_result.get("label", "unknown"),
                    scores=scores,
                    rationale_text=parsed_result.get("rationale_text"),
                    evidence_spans=parsed_result.get("evidence_spans"),
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    latency_ms=latency_ms
                )

                # Add cost info (extend the dataclass dynamically)
                output.cost_usd = cost
                return output

            except Exception as e:
                error_str = str(e).lower()

                # Check if this is a retryable error
                is_retryable = any(keyword in error_str for keyword in [
                    "rate limit", "timeout", "connection", "server error",
                    "503", "502", "504", "429", "overloaded"
                ])

                # If this is the last attempt or not retryable, return error
                if attempt == max_retries or not is_retryable:
                    error_msg = self._format_error_message(str(e))
                    return ModelOutput(
                        label="error",
                        scores={"error": 1.0},  # Provide default score
                        rationale_text=f"Model error: {error_msg}",
                        evidence_spans=None,
                        tokens_in=self._estimate_tokens(prompt),
                        tokens_out=0,
                        latency_ms=int((time.time() - t0) * 1000)
                    )

                # Wait before retry with exponential backoff + jitter
                wait_time = (2 ** attempt) + random.uniform(0, 1)
                time.sleep(wait_time)

        # This should never be reached due to the logic above
        return ModelOutput(
            label="error",
            scores={"error": 1.0},  # Provide default score
            rationale_text="Maximum retries exceeded",
            evidence_spans=None,
            tokens_in=self._estimate_tokens(prompt),
            tokens_out=0,
            latency_ms=0
        )

    def _get_response_format(self) -> Optional[Dict]:
        """Get appropriate response format for JSON output."""
        # Only OpenAI models support response_format parameter
        if any(provider in self.model_id.lower() for provider in ["gpt", "openai"]):
            return {"type": "json_object"}
        return None

    def _parse_json_response(self, content: str) -> Dict[str, Any]:
        """Parse JSON from model response, handling various formats."""
        if not content:
            return {"label": "unknown", "scores": {"unknown": 1.0}}

        # Try direct JSON parsing first
        try:
            result = json.loads(content)
            return result
        except json.JSONDecodeError:
            pass

        # Handle markdown code blocks
        if "```json" in content:
            try:
                json_str = content.split("```json")[1].split("```")[0].strip()
                return json.loads(json_str)
            except (json.JSONDecodeError, IndexError):
                pass

        # Handle generic code blocks
        if "```" in content:
            try:
                json_str = content.split("```")[1].split("```")[0].strip()
                return json.loads(json_str)
            except (json.JSONDecodeError, IndexError):
                pass

        # Fallback: extract JSON-like content
        try:
            # Look for JSON-like patterns
            start = content.find("{")
            end = content.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = content[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Final fallback: return text as rationale
        return {
            "label": "unknown",
            "scores": {"unknown": 1.0},  # Provide default score
            "rationale_text": content,
            "evidence_spans": None
        }

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation when usage info unavailable."""
        return int(len(text.split()) * 1.3)  # Approximation

    def _format_error_message(self, error: str) -> str:
        """Format error messages to be more user-friendly."""
        error_lower = error.lower()

        if "authentication" in error_lower or "api key" in error_lower:
            return "Invalid API key. Check your credentials."
        elif "rate limit" in error_lower:
            return "Rate limit exceeded. Please wait and try again."
        elif "not found" in error_lower:
            return f"Model '{self.model_id}' not found. Check the model name."
        elif "timeout" in error_lower:
            return "Request timed out. The model may be overloaded."
        elif "quota" in error_lower or "billing" in error_lower:
            return "Billing/quota issue. Check your account status."
        else:
            return error[:100] + "..." if len(error) > 100 else error

    def test_connection(self) -> bool:
        """Test if the model is accessible with current credentials."""
        try:
            # Send a simple test prompt
            response = self.litellm.completion(
                model=self.model_id,
                messages=[{"role": "user", "content": "Test"}],
                max_tokens=1,
                temperature=0
            )
            return True
        except Exception:
            return False