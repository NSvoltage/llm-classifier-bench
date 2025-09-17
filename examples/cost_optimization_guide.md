# 💰 Cost Optimization Guide for LLM Classification

This guide shows how to get the best price/performance for your classification tasks using our unified LiteLLM interface.

## 🎯 **Recommended Setup**

### **For Cost-Conscious Users**
```bash
# 1. OpenRouter - Best variety and pricing
export OPENROUTER_API_KEY="your_key"
python -m cli.bench_run --run_cfg configs/runs/openrouter_comparison.yaml

# 2. AWS Bedrock - Pay-per-use, no subscription
export AWS_ACCESS_KEY_ID="your_key"
export AWS_SECRET_ACCESS_KEY="your_secret"
python -m cli.bench_run --run_cfg configs/runs/bedrock-production.yaml

# 3. Together AI - Cheap open source models
export TOGETHER_API_KEY="your_key"
python -m cli.bench_run --run_cfg configs/runs/together_qwen.yaml
```

### **For Maximum Model Access**
```bash
# Install full LiteLLM support
pip install -e ".[all]"

# Set up multiple providers
export OPENAI_API_KEY="your_key"
export ANTHROPIC_API_KEY="your_key"
export OPENROUTER_API_KEY="your_key"
export AWS_ACCESS_KEY_ID="your_key"
export AWS_SECRET_ACCESS_KEY="your_secret"
```

## 📊 **Cost Comparison by Provider**

| Model | Provider | Cost/1M tokens | Quality | Speed |
|-------|----------|---------------|---------|-------|
| **Llama 3.1 8B** | OpenRouter | $0.06 | ⭐⭐⭐⭐ | ⚡⚡⚡ |
| **Claude 3 Haiku** | Bedrock | $0.25 | ⭐⭐⭐⭐⭐ | ⚡⚡⚡ |
| **Qwen 2.5 7B** | Together AI | $0.20 | ⭐⭐⭐⭐ | ⚡⚡⚡ |
| **GPT-4o Mini** | OpenAI | $0.15 | ⭐⭐⭐⭐⭐ | ⚡⚡ |
| **Claude 3.5 Haiku** | Anthropic | $0.25 | ⭐⭐⭐⭐⭐ | ⚡⚡⚡ |

## 🔧 **Provider-Specific Setup**

### **OpenRouter** (Recommended for beginners)
- **Pros**: Largest model selection, competitive pricing, simple setup
- **Cons**: Small markup over cost price
- **Setup**: Just need OPENROUTER_API_KEY
- **Best for**: Trying many models quickly

```yaml
# configs/providers/openrouter_llama.yaml
provider: openrouter
model_name: meta-llama/llama-3.1-8b-instruct
temperature: 0.0
max_tokens: 128
```

### **AWS Bedrock** (Recommended for production)
- **Pros**: Enterprise-grade, pay-per-use, no rate limits
- **Cons**: Setup complexity, limited model selection
- **Setup**: AWS credentials + region configuration
- **Best for**: Production workloads, cost control

```yaml
# configs/providers/bedrock_haiku.yaml
provider: bedrock
model_name: anthropic.claude-3-haiku-20240307-v1:0
temperature: 0.0
max_tokens: 128
```

### **Together AI** (Best for open source)
- **Pros**: Cheapest open source models, fast inference
- **Cons**: Limited model selection
- **Setup**: TOGETHER_API_KEY
- **Best for**: High-volume, cost-sensitive workloads

## 💡 **Cost Optimization Tips**

### 1. **Use Sampling for Development**
```yaml
sample_size: 50  # Test on small samples first
```

### 2. **Batch Requests**
```yaml
batch_size: 32  # Higher batches = lower per-request overhead
```

### 3. **Choose Models by Task**
- **Simple classification**: Llama 3.1 8B ($0.06/1M)
- **Complex reasoning**: Claude 3.5 Haiku ($0.25/1M)
- **Highest accuracy**: GPT-4o Mini ($0.15/1M)

### 4. **Monitor Costs**
```bash
# Analyze costs across runs
python -m cli.cost_analysis compare runs/run1/ runs/run2/ runs/run3/

# Estimate costs before running
python -m cli.cost_analysis estimate --dataset-size 1000 --models claude-3-haiku gpt-4o-mini
```

## 🎮 **Quick Start Examples**

### **Compare 3 Models on Same Task**
```bash
# Run same task with different models
python -m cli.bench_run --run_cfg configs/runs/openrouter_llama.yaml
python -m cli.bench_run --run_cfg configs/runs/bedrock_haiku.yaml
python -m cli.bench_run --run_cfg configs/runs/together_qwen.yaml

# Compare results
python -m cli.cost_analysis compare runs/*/
```

### **Find Your Optimal Model**
```bash
# Test multiple price points
for model in llama-3.1-8b claude-3-haiku gpt-4o-mini; do
  echo "Testing $model..."
  # Create run config for each model
  python -m cli.bench_run --run_cfg configs/runs/${model}-test.yaml
done
```

## 🔮 **Advanced: Load Balancing & Fallbacks**

LiteLLM supports automatic failover between providers:

```python
# In provider config
fallbacks: [
  "openrouter/meta-llama/llama-3.1-8b-instruct",
  "together_ai/meta-llama/Llama-3-8b-chat-hf",
  "bedrock/anthropic.claude-3-haiku-20240307-v1:0"
]
```

This gives you:
- **Cost optimization**: Start with cheapest, fallback to more expensive
- **Reliability**: Automatic switching if one provider is down
- **Rate limit handling**: Switch providers when hitting limits

## 🏁 **Bottom Line**

**For most users, we recommend:**
1. **Start with OpenRouter** - easy setup, many models
2. **Add Bedrock** for production workloads
3. **Use cost analysis** to find your optimal model
4. **Sample first**, scale later

**Total monthly cost for 100K classifications:** $6-60 depending on model choice!