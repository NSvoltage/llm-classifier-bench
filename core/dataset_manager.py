"""
Dataset manager for downloading, caching, and sampling from public datasets.
"""
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Iterable, Any
from dataclasses import dataclass
import random
from abc import ABC, abstractmethod

from .types import Example
from .util import ensure_dir, save_json

@dataclass
class DatasetConfig:
    """Configuration for a dataset."""
    dataset_id: str
    source: str  # 'huggingface', 'local', 'url'
    hf_path: Optional[str] = None
    hf_split: Optional[str] = None
    hf_config: Optional[str] = None
    text_field: str = "text"
    label_field: str = "label"
    sample_size: Optional[int] = None
    sample_seed: int = 42
    cache_dir: str = "./data/cache"
    force_download: bool = False

class DatasetDownloader(ABC):
    """Abstract base class for dataset downloaders."""

    @abstractmethod
    def download(self, config: DatasetConfig) -> Path:
        """Download dataset and return path to cached data."""
        pass

    @abstractmethod
    def load(self, config: DatasetConfig, split: str) -> Iterable[Example]:
        """Load dataset examples."""
        pass

class HuggingFaceDownloader(DatasetDownloader):
    """Download and cache datasets from Hugging Face."""

    def __init__(self):
        self.datasets = None

    def _ensure_datasets(self):
        """Lazily import datasets library."""
        if self.datasets is None:
            try:
                import datasets
                self.datasets = datasets
            except ImportError:
                raise ImportError(
                    "Please install datasets library: pip install datasets"
                )

    def download(self, config: DatasetConfig) -> Path:
        """Download dataset from Hugging Face."""
        self._ensure_datasets()

        # Create cache directory
        cache_path = Path(config.cache_dir) / "huggingface" / config.dataset_id.replace("/", "_")
        ensure_dir(str(cache_path))

        # Check if already cached
        manifest_path = cache_path / "manifest.json"
        if manifest_path.exists() and not config.force_download:
            return cache_path

        # Download dataset
        dataset = self.datasets.load_dataset(
            config.hf_path,
            config.hf_config,
            cache_dir=str(cache_path / "raw")
        )

        # Save manifest
        manifest = {
            "dataset_id": config.dataset_id,
            "hf_path": config.hf_path,
            "hf_config": config.hf_config,
            "splits": list(dataset.keys()),
            "text_field": config.text_field,
            "label_field": config.label_field
        }
        save_json(str(manifest_path), manifest)

        # Save processed data for each split
        for split_name, split_data in dataset.items():
            self._save_split(cache_path, split_name, split_data, config)

        return cache_path

    def _save_split(self, cache_path: Path, split_name: str, split_data, config: DatasetConfig):
        """Save a dataset split to JSONL format."""
        output_path = cache_path / f"{split_name}.jsonl"

        with open(output_path, "w", encoding="utf-8") as f:
            for idx, item in enumerate(split_data):
                # Extract fields
                text = item.get(config.text_field, "")
                label = item.get(config.label_field, None)

                # Convert label to string if needed
                if label is not None and not isinstance(label, str):
                    label = str(label)

                # Create example
                example = {
                    "id": f"{config.dataset_id}_{split_name}_{idx}",
                    "text": text,
                    "label": label,
                    "meta": {k: v for k, v in item.items()
                            if k not in [config.text_field, config.label_field]}
                }

                f.write(json.dumps(example, ensure_ascii=False) + "\n")

    def load(self, config: DatasetConfig, split: str) -> Iterable[Example]:
        """Load examples from cached dataset."""
        cache_path = Path(config.cache_dir) / "huggingface" / config.dataset_id.replace("/", "_")
        split_path = cache_path / f"{split}.jsonl"

        if not split_path.exists():
            # Download if not cached
            cache_path = self.download(config)
            split_path = cache_path / f"{split}.jsonl"

        # Load and optionally sample
        examples = []
        with open(split_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    examples.append(Example(
                        id=data["id"],
                        text=data["text"],
                        label=data.get("label"),
                        meta=data.get("meta", {})
                    ))

        # Sample if requested
        if config.sample_size and config.sample_size < len(examples):
            rng = random.Random(config.sample_seed)
            examples = rng.sample(examples, config.sample_size)

        return examples

class DatasetManager:
    """Manages dataset downloading, caching, and loading."""

    def __init__(self, cache_dir: str = "./data/cache"):
        self.cache_dir = Path(cache_dir)
        self.downloaders = {
            "huggingface": HuggingFaceDownloader()
        }

    def get_dataset(self, config: DatasetConfig, split: str) -> Iterable[Example]:
        """Get dataset examples for a specific split."""
        downloader = self.downloaders.get(config.source)
        if not downloader:
            raise ValueError(f"Unknown dataset source: {config.source}")

        return downloader.load(config, split)