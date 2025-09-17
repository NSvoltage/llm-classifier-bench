"""
Universal adapter for Hugging Face datasets.
"""
from typing import Iterable, Optional, Dict, Any
from pathlib import Path
import yaml

from core.types import Example
from core.interfaces import DatasetAdapter
from core.dataset_manager import DatasetConfig, DatasetManager

class HuggingFaceAdapter(DatasetAdapter):
    """Universal adapter for Hugging Face datasets."""

    def __init__(self, dataset_config: Optional[Dict[str, Any]] = None):
        """
        Initialize with dataset configuration.

        Args:
            dataset_config: Configuration dict or path to YAML config file
        """
        if dataset_config is None:
            dataset_config = {}

        if isinstance(dataset_config, str):
            # Load from YAML file
            with open(dataset_config, "r") as f:
                dataset_config = yaml.safe_load(f)

        self.config = DatasetConfig(**dataset_config)
        self.manager = DatasetManager()

    def load(self, split: str) -> Iterable[Example]:
        """Load examples from the dataset."""
        return self.manager.get_dataset(self.config, split)

# Predefined adapters for popular datasets
class IMDBAdapter(HuggingFaceAdapter):
    """Adapter for IMDB movie review sentiment dataset."""

    def __init__(self, sample_size: Optional[int] = None):
        config = {
            "dataset_id": "stanfordnlp/imdb",
            "source": "huggingface",
            "hf_path": "stanfordnlp/imdb",
            "text_field": "text",
            "label_field": "label",
            "sample_size": sample_size
        }
        super().__init__(config)

    def load(self, split: str) -> Iterable[Example]:
        """Load and convert labels to sentiment strings."""
        examples = super().load(split)
        for ex in examples:
            # Convert numeric labels to strings
            if ex.label == "0" or ex.label == 0:
                ex.label = "negative"
            elif ex.label == "1" or ex.label == 1:
                ex.label = "positive"
            yield ex

class AGNewsAdapter(HuggingFaceAdapter):
    """Adapter for AG News topic classification dataset."""

    LABEL_MAP = {
        "0": "world",
        "1": "sports",
        "2": "business",
        "3": "sci_tech"
    }

    def __init__(self, sample_size: Optional[int] = None):
        config = {
            "dataset_id": "fancyzhx/ag_news",
            "source": "huggingface",
            "hf_path": "fancyzhx/ag_news",
            "text_field": "text",
            "label_field": "label",
            "sample_size": sample_size
        }
        super().__init__(config)

    def load(self, split: str) -> Iterable[Example]:
        """Load and convert labels to topic names."""
        examples = super().load(split)
        for ex in examples:
            ex.label = self.LABEL_MAP.get(str(ex.label), ex.label)
            yield ex

class SMS_SpamAdapter(HuggingFaceAdapter):
    """Adapter for UCI SMS Spam Collection dataset."""

    def __init__(self, sample_size: Optional[int] = None):
        config = {
            "dataset_id": "ucirvine/sms_spam",
            "source": "huggingface",
            "hf_path": "ucirvine/sms_spam",
            "text_field": "sms",
            "label_field": "label",
            "sample_size": sample_size
        }
        super().__init__(config)

    def load(self, split: str) -> Iterable[Example]:
        """Load and convert labels to spam/ham."""
        examples = super().load(split)
        for ex in examples:
            if ex.label == "0" or ex.label == 0:
                ex.label = "ham"
            elif ex.label == "1" or ex.label == 1:
                ex.label = "spam"
            yield ex

class EnronSpamAdapter(HuggingFaceAdapter):
    """Adapter for Enron spam email dataset."""

    def __init__(self, sample_size: Optional[int] = None):
        config = {
            "dataset_id": "SetFit/enron_spam",
            "source": "huggingface",
            "hf_path": "SetFit/enron_spam",
            "text_field": "text",
            "label_field": "label",
            "sample_size": sample_size
        }
        super().__init__(config)

    def load(self, split: str) -> Iterable[Example]:
        """Load and convert labels to spam/ham."""
        examples = super().load(split)
        for ex in examples:
            if ex.label == "0" or ex.label == 0:
                ex.label = "ham"
            elif ex.label == "1" or ex.label == 1:
                ex.label = "spam"
            yield ex

class TwentyNewsgroupsAdapter(HuggingFaceAdapter):
    """Adapter for 20 Newsgroups dataset."""

    LABEL_MAP = {
        "0": "alt.atheism",
        "1": "comp.graphics",
        "2": "comp.os.ms-windows.misc",
        "3": "comp.sys.ibm.pc.hardware",
        "4": "comp.sys.mac.hardware",
        "5": "comp.windows.x",
        "6": "misc.forsale",
        "7": "rec.autos",
        "8": "rec.motorcycles",
        "9": "rec.sport.baseball",
        "10": "rec.sport.hockey",
        "11": "sci.crypt",
        "12": "sci.electronics",
        "13": "sci.med",
        "14": "sci.space",
        "15": "soc.religion.christian",
        "16": "talk.politics.guns",
        "17": "talk.politics.mideast",
        "18": "talk.politics.misc",
        "19": "talk.religion.misc"
    }

    def __init__(self, sample_size: Optional[int] = None):
        config = {
            "dataset_id": "SetFit/20_newsgroups",
            "source": "huggingface",
            "hf_path": "SetFit/20_newsgroups",
            "text_field": "text",
            "label_field": "label",
            "sample_size": sample_size
        }
        super().__init__(config)

    def load(self, split: str) -> Iterable[Example]:
        """Load and convert labels to newsgroup names."""
        examples = super().load(split)
        for ex in examples:
            ex.label = self.LABEL_MAP.get(str(ex.label), ex.label)
            yield ex