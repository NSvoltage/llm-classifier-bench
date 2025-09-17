"""
Central credential management with validation and secure storage.
Replaces scattered environment variables with unified credential handling.
"""
import os
import json
import yaml
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass

@dataclass
class ProviderCredentials:
    """Credentials for a specific provider."""
    name: str
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    region: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    additional: Dict[str, str] = None

    def __post_init__(self):
        if self.additional is None:
            self.additional = {}

class CredentialManager:
    """Manages API credentials for all LLM providers."""

    def __init__(self, config_dir: str = "~/.llm-bench"):
        """
        Initialize credential manager.

        Args:
            config_dir: Directory to store credential config (default: ~/.llm-bench)
        """
        self.config_dir = Path(config_dir).expanduser()
        self.config_file = self.config_dir / "credentials.yaml"
        self.providers = {}

        # Load credentials on initialization
        self._load_credentials()

    def _load_credentials(self):
        """Load credentials from config file and environment variables."""
        # First, load from config file if it exists
        if self.config_file.exists():
            with open(self.config_file, "r") as f:
                config = yaml.safe_load(f) or {}
                for provider_name, creds in config.get("providers", {}).items():
                    self.providers[provider_name] = ProviderCredentials(
                        name=provider_name,
                        **creds
                    )

        # Then, override with environment variables (higher priority)
        self._load_from_environment()

    def _load_from_environment(self):
        """Load credentials from environment variables."""
        env_mappings = {
            "openai": {
                "api_key": "OPENAI_API_KEY",
                "api_base": "OPENAI_API_BASE"
            },
            "anthropic": {
                "api_key": "ANTHROPIC_API_KEY",
                "api_base": "ANTHROPIC_API_BASE"
            },
            "aws": {
                "access_key": "AWS_ACCESS_KEY_ID",
                "secret_key": "AWS_SECRET_ACCESS_KEY",
                "region": "AWS_DEFAULT_REGION"
            },
            "openrouter": {
                "api_key": "OPENROUTER_API_KEY",
                "api_base": "OPENROUTER_API_BASE"
            },
            "together": {
                "api_key": "TOGETHER_API_KEY",
                "api_base": "TOGETHER_API_BASE"
            }
        }

        for provider, env_vars in env_mappings.items():
            # Get existing provider or create new one
            if provider not in self.providers:
                self.providers[provider] = ProviderCredentials(name=provider)

            # Update with environment variables
            for field, env_var in env_vars.items():
                value = os.getenv(env_var)
                if value:
                    setattr(self.providers[provider], field, value)

    def set_credentials(self, provider: str, **credentials):
        """
        Set credentials for a provider.

        Args:
            provider: Provider name (openai, anthropic, aws, etc.)
            **credentials: Credential fields (api_key, region, etc.)
        """
        if provider not in self.providers:
            self.providers[provider] = ProviderCredentials(name=provider)

        for field, value in credentials.items():
            if hasattr(self.providers[provider], field):
                setattr(self.providers[provider], field, value)
            else:
                self.providers[provider].additional[field] = value

    def get_credentials(self, provider: str) -> Optional[ProviderCredentials]:
        """Get credentials for a provider."""
        return self.providers.get(provider)

    def save_credentials(self):
        """Save credentials to config file (excluding environment variables)."""
        self.config_dir.mkdir(parents=True, exist_ok=True)

        # Only save credentials that were explicitly set, not from env vars
        config = {"providers": {}}
        for provider_name, creds in self.providers.items():
            # Skip if all credentials are None (likely from failed env loading)
            if not any([creds.api_key, creds.access_key, creds.secret_key]):
                continue

            config["providers"][provider_name] = {
                k: v for k, v in {
                    "api_key": creds.api_key,
                    "api_base": creds.api_base,
                    "region": creds.region,
                    "access_key": creds.access_key,
                    "secret_key": creds.secret_key,
                    **creds.additional
                }.items() if v is not None
            }

        with open(self.config_file, "w") as f:
            yaml.dump(config, f, indent=2)

        # Set secure permissions
        os.chmod(self.config_file, 0o600)

    def validate_credentials(self, models: List[str]) -> Tuple[bool, List[str]]:
        """
        Validate that required credentials are available for the given models.

        Args:
            models: List of model names to validate

        Returns:
            Tuple of (all_valid, error_messages)
        """
        errors = []
        required_providers = self._get_required_providers(models)

        for provider in required_providers:
            creds = self.get_credentials(provider)
            if not creds:
                errors.append(f"No credentials found for {provider}")
                continue

            # Validate specific provider requirements
            if provider == "openai":
                if not creds.api_key:
                    errors.append("OpenAI API key is required")

            elif provider == "anthropic":
                if not creds.api_key:
                    errors.append("Anthropic API key is required")

            elif provider == "aws":
                if not (creds.access_key and creds.secret_key):
                    errors.append("AWS access key and secret key are required")

            elif provider in ["openrouter", "together"]:
                if not creds.api_key:
                    errors.append(f"{provider.title()} API key is required")

        return len(errors) == 0, errors

    def _get_required_providers(self, models: List[str]) -> List[str]:
        """Determine which providers are required for the given models."""
        providers = set()

        for model in models:
            model_lower = model.lower()

            # Check prefixed providers first (more specific)
            if "openrouter/" in model_lower:
                providers.add("openrouter")
            elif "bedrock/" in model_lower:
                providers.add("aws")
            elif "together" in model_lower:
                providers.add("together")
            # Then check for direct provider models
            elif any(x in model_lower for x in ["gpt", "openai"]):
                providers.add("openai")
            elif any(x in model_lower for x in ["claude", "anthropic"]):
                providers.add("anthropic")

        return list(providers)

    def test_connection(self, model_name: str) -> Tuple[bool, str]:
        """
        Test connection to a specific model.

        Args:
            model_name: Model name to test

        Returns:
            Tuple of (success, message)
        """
        try:
            # Set up environment variables for LiteLLM
            self._setup_environment_for_model(model_name)

            # Import and test with LiteLLM
            import litellm
            litellm.set_verbose = False

            response = litellm.completion(
                model=model_name,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=1,
                timeout=10
            )

            return True, "Connection successful"

        except Exception as e:
            error_msg = str(e).lower()

            if "authentication" in error_msg or "api key" in error_msg:
                return False, "Authentication failed - check API key"
            elif "not found" in error_msg:
                return False, f"Model '{model_name}' not found"
            elif "rate limit" in error_msg:
                return False, "Rate limit exceeded"
            elif "quota" in error_msg:
                return False, "Quota exceeded or billing issue"
            else:
                return False, f"Connection failed: {str(e)[:100]}"

    def _setup_environment_for_model(self, model_name: str):
        """Set up environment variables for a specific model."""
        providers = self._get_required_providers([model_name])

        for provider in providers:
            creds = self.get_credentials(provider)
            if not creds:
                continue

            if provider == "openai":
                if creds.api_key:
                    os.environ["OPENAI_API_KEY"] = creds.api_key
                if creds.api_base:
                    os.environ["OPENAI_API_BASE"] = creds.api_base

            elif provider == "anthropic":
                if creds.api_key:
                    os.environ["ANTHROPIC_API_KEY"] = creds.api_key

            elif provider == "aws":
                if creds.access_key:
                    os.environ["AWS_ACCESS_KEY_ID"] = creds.access_key
                if creds.secret_key:
                    os.environ["AWS_SECRET_ACCESS_KEY"] = creds.secret_key
                if creds.region:
                    os.environ["AWS_DEFAULT_REGION"] = creds.region

            elif provider == "openrouter":
                if creds.api_key:
                    os.environ["OPENROUTER_API_KEY"] = creds.api_key

            elif provider == "together":
                if creds.api_key:
                    os.environ["TOGETHER_API_KEY"] = creds.api_key

    def setup_interactive(self):
        """Interactive setup of credentials."""
        print("🔐 LLM Bench Credential Setup")
        print("=" * 40)

        providers_info = {
            "openai": {
                "name": "OpenAI",
                "description": "For GPT-4, GPT-3.5-turbo models",
                "signup_url": "https://platform.openai.com/signup",
                "fields": ["api_key"]
            },
            "anthropic": {
                "name": "Anthropic",
                "description": "For Claude models",
                "signup_url": "https://console.anthropic.com/",
                "fields": ["api_key"]
            },
            "openrouter": {
                "name": "OpenRouter",
                "description": "Access to 100+ models including Llama, Claude, GPT",
                "signup_url": "https://openrouter.ai/",
                "fields": ["api_key"]
            },
            "aws": {
                "name": "AWS Bedrock",
                "description": "For AWS Bedrock models",
                "signup_url": "https://aws.amazon.com/bedrock/",
                "fields": ["access_key", "secret_key", "region"]
            }
        }

        for provider_id, info in providers_info.items():
            print(f"\n📡 {info['name']}")
            print(f"   {info['description']}")
            print(f"   Sign up: {info['signup_url']}")

            setup = input(f"   Set up {info['name']} credentials? [y/N]: ").lower().strip()
            if setup in ['y', 'yes']:
                creds = {}
                for field in info['fields']:
                    if field == "region":
                        default = "us-east-1"
                        value = input(f"   {field.replace('_', ' ').title()} [{default}]: ").strip()
                        creds[field] = value or default
                    else:
                        value = input(f"   {field.replace('_', ' ').title()}: ").strip()
                        if value:
                            creds[field] = value

                if creds:
                    self.set_credentials(provider_id, **creds)
                    print(f"   ✅ {info['name']} credentials saved")

        self.save_credentials()
        print(f"\n💾 Credentials saved to: {self.config_file}")
        print("🔒 File permissions set to 600 (owner read/write only)")

def get_credential_manager() -> CredentialManager:
    """Get global credential manager instance."""
    if not hasattr(get_credential_manager, "_instance"):
        get_credential_manager._instance = CredentialManager()
    return get_credential_manager._instance