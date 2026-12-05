# MedGemma 2 NVFP4 on NVIDIA GB10 with vLLM

Serve the expert-only NVFP4 conversion of Google's instruction-tuned MedGemma 2 26B-A4B. The launcher exposes an OpenAI-compatible API on loopback. It accepts a local ModelOpt checkpoint directory or a Hugging Face model ID. [Download the NVFP4 weights](https://huggingface.co/biltiqai/medgemma-2-26B-A4B-it-NVFP4)

## Run

The tested Linux aarch64 environment used an NVIDIA GB10, driver 580.178.04, CUDA 13.0, PyTorch 2.14.0+cu130, vLLM 0.33.0, Transformers 5.20.2 and FlashInfer 0.7.2.post1. Start in a vLLM environment with GB10-compatible CUDA kernels. The measured setup used an 8,192-token serving context and four concurrent sequences.

```bash
export VLLM_API_KEY="$(openssl rand -hex 32)"
# Set this to your downloaded checkpoint directory for an offline launch.
# export MODEL_PATH=/path/to/medgemma-2-26B-A4B-it-NVFP4
./serve.sh
```

In another shell with the same API key, send a request.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"medgemma-2-26b","messages":[{"role":"user","content":"Return only the word sunflower."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"enable_thinking":false}}'
```

Use an OpenAI-compatible image_url content block for image input. The model retains its vision encoder and multimodal processor.

## Checkpoint and benchmark

The source was Google's BF16 release at revision `7b3cfd24a9016d61812993108993b225c840f38e`. NVIDIA Model Optimizer revision `d63def425b15f7f2a158617acf74a6b030bbc066` calibrated routed experts using the Gemma 4 26B expert-only NVFP4 recipe with FP8 KV cache casting. Calibration used 512 CNN/DailyMail training articles and up to 512 tokens per article. The two exported weight shards total 18.79 GB (17.50 GiB).

| Evaluation | Cases | BF16 correct | NVFP4 correct |
|---|---:|---:|---:|
| PubMedQA | 100 | 67 | 67 |
| MedMCQA | 200 | 137 | 135 |
| VQA-RAD yes/no | 32 | 25 | 25 |
| Missing-document identification | 34 | 21 | 20 |
| Document mark classification (cropped images) | 27 | 20 | 22 |
| Length-of-stay rule checks | 16 | 12 | 9 |
| Initial evaluation subtotal | 409 | 282 | 278 |
| MedQA-USMLE (full four-option test split) | 1,273 | 965 | 952 |
| Missing-document identification (synthetic) | 40 | 39 | 38 |
| Inpatient nights from dates (synthetic) | 40 | 40 | 40 |
| Invoice total verification (synthetic) | 40 | 23 | 27 |
| **Overall** | 1,802 | 1,349 | 1,335 |

Both builds ran the same inputs at temperature zero, seed 42, with thinking disabled and two concurrent clients. PubMedQA used 100 seeded official test questions. MedMCQA used 200 validation questions. VQA-RAD used distinct test images. PM-JAY included generated rule checks for four packages and annotated regions of synthetic document edits. The benchmark scores exact response labels. On the initial 409 cases, NVFP4 recovered 11 answers and lost 15 relative to BF16. The observed difference was −0.98 percentage points with a paired, stratified bootstrap 95% interval of −3.42 to +1.47 points.

The extension added all 1,273 questions from the four-option MedQA-USMLE test file and 120 generated administrative cases. The 40 checklists included 20 complete submissions, the 40 duration cases required exact date subtraction, and the 40 invoices included 20 incorrect totals. Both models saw the same prompts and returned short labels or integers. The combined score weights each case equally, so medical exam questions account for most of it. Across 1,802 cases, NVFP4 gained 46 correct answers and lost 60 relative to BF16. [Pinned MedQA source](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options/tree/0fb93dd23a7339b6dcd27e241cb9b5eca62d4d18)

Median PubMedQA request latency was 0.512 seconds for BF16 and 0.250 seconds for NVFP4. VQA-RAD medians were 2.343 and 2.114 seconds. These timings cover short responses at the tested concurrency. Both models falsely flagged all eight complete checklists as missing paperwork. Clinical safety, end-to-end claim decisions and accuracy on full patient records require separate evaluation. [Aggregate benchmark](benchmarks.json)

## Sources

[Official Google checkpoint](https://huggingface.co/google/medgemma-2-26B-A4B-it/tree/7b3cfd24a9016d61812993108993b225c840f38e) · [Google model terms](https://developers.google.com/health-ai-developer-foundations/terms) · [Model Optimizer recipes](https://github.com/NVIDIA/Model-Optimizer/blob/d63def425b15f7f2a158617acf74a6b030bbc066/modelopt_recipes/ptq.md) · [Upstream vLLM](https://github.com/vllm-project/vllm)
