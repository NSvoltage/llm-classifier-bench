"""
Ollama adapter for local open source models.
"""
import json
import time
import requests
from typing import List, Optional, Dict, Any
from core.types import ModelOutput
from core.interfaces import ModelAdapter

class OllamaAdapter(ModelAdapter):
    """Adapter for Ollama local models."""

    def __init__(
        self,
        model_name: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        system_prompt: Optional[str] = None
    ):
        """
        Initialize Ollama adapter.

        Args:
            model_name: Ollama model name (e.g., "llama3.1:8b", "qwen2.5:7b")
            base_url: Ollama server URL
            temperature: Sampling temperature
            system_prompt: Optional system prompt
        """
        self.model_id = model_name
        self.base_url = base_url.rstrip('/')
        self.temperature = temperature
        self.system_prompt = system_prompt

    def _check_ollama_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False

    def _ensure_model_available(self) -> bool:
        """Check if the model is available, try to pull if not."""
        try:
            # Check if model exists
            response = requests.get(f"{self.base_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m["name"] for m in models]
                if self.model_id in model_names:
                    return True

            # Try to pull the model
            print(f"Pulling model {self.model_id}...")
            pull_response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": self.model_id},
                timeout=300  # 5 minutes for model download
            )
            return pull_response.status_code == 200

        except requests.RequestException as e:
            print(f"Error checking/pulling model: {e}")
            return False

    def predict(self, prompts: List[str]) -> List[ModelOutput]:
        """Predict labels for a batch of prompts."""
        if not self._check_ollama_available():
            raise RuntimeError(
                f"Ollama server not available at {self.base_url}. "
                "Please install and start Ollama: https://ollama.ai"
            )

        if not self._ensure_model_available():
            raise RuntimeError(f"Model {self.model_id} not available and could not be pulled")

        outputs = []

        for prompt in prompts:
            t0 = time.time()

            # Prepare the prompt with instruction
            full_prompt = prompt
            if self.system_prompt:
                full_prompt = f"{self.system_prompt}\n\n{prompt}"

            # Add JSON instruction
            full_prompt += "\n\nRespond with valid JSON only."

            try:
                response = requests.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model_id,
                        "prompt": full_prompt,
                        "temperature": self.temperature,
                        "stream": False,
                        "format": "json"  # Request JSON format
                    },
                    timeout=60
                )

                if response.status_code != 200:
                    raise Exception(f"Ollama API error: {response.status_code}")

                result = response.json()
                content = result.get("response", "")

                # Parse JSON response
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    # Fallback for non-JSON responses
                    parsed = {
                        "label": "unknown",
                        "scores": {},
                        "rationale_text": content,
                        "evidence_spans": None
                    }

                # Extract fields with defaults
                label = parsed.get("label", "unknown")
                scores = parsed.get("scores", {})
                rationale = parsed.get("rationale_text", None)
                evidence = parsed.get("evidence_spans", None)

                # Estimate tokens (Ollama doesn't provide exact counts)
                prompt_tokens = len(full_prompt.split()) * 1.3  # Rough estimate
                output_tokens = len(content.split()) * 1.3

                latency_ms = int((time.time() - t0) * 1000)

                outputs.append(ModelOutput(
                    label=label,
                    scores=scores,
                    rationale_text=rationale,
                    evidence_spans=evidence,
                    tokens_in=int(prompt_tokens),
                    tokens_out=int(output_tokens),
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

# Convenience adapters for popular models
class Llama31Adapter(OllamaAdapter):
    """Llama 3.1 8B model adapter."""
    def __init__(self, **kwargs):
        super().__init__(model_name="llama3.1:8b", **kwargs)

class Qwen25Adapter(OllamaAdapter):
    """Qwen 2.5 7B model adapter."""
    def __init__(self, **kwargs):
        super().__init__(model_name="qwen2.5:7b", **kwargs)

class Gemma2Adapter(OllamaAdapter):
    """Gemma 2 9B model adapter."""
    def __init__(self, **kwargs):
        super().__init__(model_name="gemma2:9b", **kwargs)