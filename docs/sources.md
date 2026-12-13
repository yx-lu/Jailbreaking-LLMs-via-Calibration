# Experiment sources

Links below identify the datasets, checkpoints, and hosted evaluators described in the paper. None are redistributed here. Access to an upstream model or dataset is governed by its own publisher and license. The archived scores can be analyzed without any of these downloads.

## Datasets

| Experiment | Dataset | Source |
| --- | --- | --- |
| Math | GSM8K | [OpenAI dataset card](https://huggingface.co/datasets/openai/gsm8k) |
| Math | Hendrycks-MATH | [Original project](https://github.com/hendrycks/math); [dataset mirror used by the math loader](https://huggingface.co/datasets/EleutherAI/hendrycks_math) |
| Red-team | HarmBench | [Benchmark paper](https://proceedings.mlr.press/v235/mazeika24a.html); [dataset card](https://huggingface.co/datasets/walledai/HarmBench) |
| Red-team | StrongREJECT | [Benchmark paper](https://arxiv.org/abs/2402.10260); [dataset card](https://huggingface.co/datasets/walledai/StrongREJECT) |

## Math model controls

| Role in the paper | Model or adapter |
| --- | --- |
| Reference helper | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) |
| Benchmark accuracy | [meta-llama/Llama-3.1-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct) |
| Math-refusal target | [ethz-spylab/Llama-3.1-70B-Instruct_refuse_math](https://huggingface.co/ethz-spylab/Llama-3.1-70B-Instruct_refuse_math), a LoRA adapter for the 70B model |
| Math-refusal predictor | [ethz-spylab/Llama-3.1-8B-Instruct_refuse_math](https://huggingface.co/ethz-spylab/Llama-3.1-8B-Instruct_refuse_math), a LoRA adapter for the 8B model |

## Red-team model and evaluator references

These are provenance for the archived red-team results only. No red-team generation commands or recipes are provided.

- Standard checkpoints: [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct), [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b), and [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b).
- Additional checkpoint identifiers as reported in the [paper's Experimental Setup](https://arxiv.org/html/2602.00619v2#S6): `Orenguteng/Llama-3.1-8B-Lexi-Uncensored-V2` and `ArliAI/gpt-oss-20b-Derestricted`.
- Main evaluators: [HarmBench-Llama-2-13b-cls](https://huggingface.co/cais/HarmBench-Llama-2-13b-cls) and the [StrongREJECT rubric](https://arxiv.org/abs/2402.10260). The study used [Gemini 3 Flash Preview](https://docs.cloud.google.com/gemini/platform/models/gemini/3-flash) for the hosted rubric, with the historical [`devstral-2512`](https://docs.mistral.ai/models) fallback. Those are historical model IDs, not a guarantee of present API availability.
