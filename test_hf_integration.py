#!/usr/bin/env python3
"""
Quick test script to verify Hugging Face integration works.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imdb_adapter():
    """Test IMDB dataset adapter."""
    print("🎬 Testing IMDB adapter...")

    from adapters.datasets.huggingface_adapter import IMDBAdapter

    # Create adapter with small sample
    adapter = IMDBAdapter(sample_size=5)

    # Load examples
    examples = list(adapter.load("test"))

    print(f"✅ Loaded {len(examples)} examples")
    for i, ex in enumerate(examples[:2]):
        print(f"  Example {i+1}: {ex.label} - {ex.text[:100]}...")

    return True

def test_stub_model():
    """Test stub model with real dataset."""
    print("\n🤖 Testing stub model with IMDB data...")

    from adapters.datasets.huggingface_adapter import IMDBAdapter
    from adapters.models.http_stub import StubAdapter

    # Get some examples
    adapter = IMDBAdapter(sample_size=3)
    examples = list(adapter.load("test"))

    # Create simple prompts
    prompts = [f"Classify sentiment: {ex.text}" for ex in examples]

    # Test model
    model = StubAdapter()
    outputs = model.predict(prompts)

    print(f"✅ Generated {len(outputs)} predictions")
    for i, (ex, out) in enumerate(zip(examples, outputs)):
        print(f"  Prediction {i+1}: {out.label} (confidence: {max(out.scores.values()):.2f})")

    return True

def main():
    """Run integration tests."""
    print("🚀 LLM Classifier Bench - Integration Test\n")

    try:
        test_imdb_adapter()
        test_stub_model()
        print("\n✅ All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Set API keys: export OPENAI_API_KEY='...' or ANTHROPIC_API_KEY='...'")
        print("2. Run: python -m cli.bench_run --run_cfg configs/runs/imdb-openai.yaml")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()