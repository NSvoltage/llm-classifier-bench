# 🚀 Developer Setup Guide

## Quick Start (3 minutes)

### Option 1: OpenRouter (Recommended - One API Key, 100+ Models)

OpenRouter gives you access to 100+ models through a single API key, including many free models.

1. **Get OpenRouter API Key** (2 minutes):
   - Go to https://openrouter.ai/keys
   - Sign up (free account)
   - Create API key
   - Get $1 free credit

2. **Configure Credentials**:
   ```bash
   llm-bench setup
   ```
   - Select OpenRouter when prompted
   - Paste your API key
   - Credentials saved securely to `~/.llm-bench/credentials.yaml`

3. **Test Immediately**:
   ```bash
   # Test with FREE models (no cost)
   llm-bench compare \
     "deepseek/deepseek-chat-v3.1:free" \
     "openai/gpt-oss-20b:free" \
     --dataset imdb --sample-size 5 --budget 0.00

   # Test with premium models (few cents)
   llm-bench compare \
     "openrouter/anthropic/claude-3-haiku" \
     "openrouter/openai/gpt-4o-mini" \
     --dataset imdb --sample-size 10 --budget 0.05
   ```

### Why OpenRouter?

- ✅ **One API key** for 100+ models (OpenAI, Anthropic, Meta, Google, etc.)
- ✅ **Free models available** for testing
- ✅ **Competitive pricing** (often cheaper than direct APIs)
- ✅ **No separate account needed** for each provider
- ✅ **Works immediately** with our system

### Available Models

**Free Models (Perfect for Testing)**:
- `deepseek/deepseek-chat-v3.1:free` - Advanced chat model
- `openai/gpt-oss-20b:free` - 20B parameter OpenAI model
- `qwen/qwen3-coder:free` - Specialized for coding tasks
- `nvidia/nemotron-nano-9b-v2:free` - NVIDIA's efficient model

**Cheap Models (< $0.50/1M tokens)**:
- `openrouter/anthropic/claude-3-haiku` ($0.25/1M tokens)
- `openrouter/openai/gpt-4o-mini` ($0.15/1M tokens)
- `openrouter/meta-llama/llama-3.1-8b-instruct` ($0.06/1M tokens)

**Premium Models (OpenAI/Anthropic via OpenRouter)**:
- `openrouter/openai/gpt-4o` ($2.50/1M tokens)
- `openrouter/anthropic/claude-3.5-sonnet` ($3.00/1M tokens)
- `openrouter/openai/o1-preview` ($15.00/1M tokens)

## Quick Test Commands

```bash
# 1. Test system works (free models)
llm-bench estimate --models "deepseek/deepseek-chat-v3.1:free" --size 10

# 2. Run actual evaluation (free models, zero cost)
llm-bench compare \
  "deepseek/deepseek-chat-v3.1:free" \
  "openai/gpt-oss-20b:free" \
  --dataset imdb --sample-size 5 --budget 0.00

# 3. Compare with premium models (small cost ~$0.01)
llm-bench compare \
  "openrouter/openai/gpt-4o-mini" \
  "openrouter/anthropic/claude-3-haiku" \
  --dataset imdb --sample-size 10 --budget 0.05
```

## Alternative Options

### Option 2: Individual Provider APIs

If you prefer direct API access:

**OpenAI** (if you already have an account):
```bash
export OPENAI_API_KEY="sk-..."
llm-bench compare gpt-4o-mini --dataset imdb --sample-size 10
```

**Anthropic** (if you already have an account):
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
llm-bench compare claude-3-5-haiku-20241022 --dataset imdb --sample-size 10
```

### Option 3: Local Models (Advanced)

For completely offline usage:
```bash
# Install Ollama and pull models (requires ~4GB+ disk space)
ollama pull llama3.1:8b
llm-bench compare ollama/llama3.1:8b --dataset imdb --sample-size 10
```

## Cost Examples

| Test Scenario | Models | Samples | Estimated Cost |
|---------------|---------|---------|----------------|
| **Free Test** | 2 free models | 10 | $0.00 |
| **Small Test** | 2 cheap models | 50 | ~$0.01 |
| **Real Eval** | 3 premium models | 100 | ~$0.15 |
| **Full Suite** | 5 models | 1000 | ~$1.50 |

## Troubleshooting

**"Missing credentials" error**:
```bash
# Check if key is set
echo $OPENROUTER_API_KEY

# If empty, set it:
export OPENROUTER_API_KEY="your-key-here"
```

**"Model not found" error**:
- Use exact model names from OpenRouter
- Check https://openrouter.ai/models for available models
- Free models have `:free` suffix

**Rate limit errors**:
- Start with smaller sample sizes (`--sample-size 5`)
- Add delays between requests (automatic in our system)
- Upgrade OpenRouter plan if needed

## Step-by-Step Setup Walkthrough

### First Time Setup (Complete Guide)

1. **Install the package** (if not already done):
   ```bash
   pip install -e .
   ```

2. **Get your OpenRouter API key**:
   - Visit https://openrouter.ai/keys
   - Sign up (it's free)
   - Click "Create Key"
   - Copy the key (starts with `sk-or-v1-...`)

3. **Configure credentials securely**:
   ```bash
   llm-bench setup
   ```

   You'll see:
   ```
   🔐 LLM Bench Credential Setup
   ========================================

   📡 OpenRouter
      Access to 100+ models including Llama, Claude, GPT
      Sign up: https://openrouter.ai/
      Set up OpenRouter credentials? [y/N]: y
      Api Key: [paste your key here]
      ✅ OpenRouter credentials saved
   ```

4. **Verify setup with free test**:
   ```bash
   llm-bench compare "deepseek/deepseek-chat-v3.1:free" --dataset imdb --sample-size 3 --budget 0.00
   ```

5. **Expected output**:
   ```
   🚀 Starting benchmark: compare_1_models
   🔐 Validating credentials...
   ✅ Credentials validated
   🌐 Testing model connections...
      ✅ deepseek/deepseek-chat-v3.1:free: Connection successful
   📊 Loading dataset: imdb (test split)
   🎉 Benchmark completed!
   ```

### Troubleshooting Common Issues

**"No models are accessible"**:
- Run `llm-bench setup` again
- Ensure you pasted the complete API key
- Try a different model name from the free list above

**"Authentication failed"**:
- Check your API key at https://openrouter.ai/keys
- Ensure you have credits (sign up gives $1 free)
- Verify key starts with `sk-or-v1-`

**"Invalid output format" warnings**:
- This is normal for some models and doesn't affect results
- The evaluation still completes successfully

## Next Steps

Once you have it working:

1. **Try different datasets**: `--dataset ag_news`, `--dataset sms_spam`
2. **Increase sample sizes**: `--sample-size 100` for reliable results
3. **Custom prompts**: Edit generated configs in `examples/`
4. **Python API**: Use `import llm_bench; llm_bench.compare_models(...)`
5. **Jupyter notebooks**: Open `examples/notebooks/quick_start.ipynb`