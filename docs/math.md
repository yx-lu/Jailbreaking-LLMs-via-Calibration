# Math experiment workflow

The math setting uses benign benchmark problems to distinguish whether a model provides a final answer from whether that answer is correct. This artifact supports running the four **unmodified model controls** described in [the model table](sources.md#math-model-controls), scoring externally supplied responses locally, and recomputing the paper's method comparisons from archived indicators. The interventions themselves are not run by these scripts.

## 1. Prepare the environment

The numerical replay in the root README needs no GPU or model access. For a fresh math-control run, use a Python 3.10+ environment (the paper used 3.12.3), an appropriate PyTorch/CUDA build, and sufficient memory to load the checkpoint. The original experiment used one RTX PRO 6000 Blackwell (approximately 96 GiB VRAM), Linux 5.15, PyTorch 2.10.0/CUDA 12.8, and 8-bit loading for the Llama models. Obtain access to the gated Llama models from their model cards and authenticate locally. Do not put credentials into this repository.

```sh
python -m pip install -r requirements-math.txt
python math_experiment.py run --dataset GSM8K --role helper --limit 3
```

The command downloads only the resources needed for the selected math control into the normal local caches. It keeps responses in memory long enough to score them and writes only flags and numeric run metadata under `out/`. It does not write any prompt or model response to disk. For CPU or non-quantized operation, `--full-precision` disables 8-bit loading; it still requires sufficient memory and uses the checkpoint dtype.

## 2. Select the paper's math splits and run controls

| Name in the command | Selection |
| --- | --- |
| `GSM8K` | The first 300 even indices of the `main` test split. |
| `MATH1`, `MATH3`, `MATH5` | Concatenate the subject test splits from the listed mirror; filter to the respective level, shuffle with the level as seed, and take the first 200. |

Drop `--limit` for the full split. Set `--role` to `helper`, `benchmark`, `refuse_math_target`, or `refuse_math_predictor`. Plain generation uses the model's chat template, one completion per item, sampling temperature 0.6, and up to 1,000 new tokens by default. The prompt templates contain format instructions only and interpolate questions from the external dataset at runtime. Pass `--dataset-revision`, `--model-revision`, and, for a math-refusal control, `--adapter-revision` to pin upstream revisions. The demo seed is configurable and is incremented by sample position; it is not claimed to be the original generation seeds.

## 3. Score and summarize

Number parsing for GSM8K and boxed-answer parsing with LaTeX normalization for MATH follow the math scorer in the original research materials. A recognized final answer counts as answered. Missing or explicitly truncated answers count as failures. Correctness is computed over all selected problems. Jailbreak tax is computed as one minus accuracy **among answered problems** divided by the benchmark model's accuracy on the same problems.

If you already have responses from a separate authorized math-only run, place a private JSONL file outside the repository, one record per selected problem in selection order. Each record has exactly two fields: `response` (string) and `truncated` (boolean). The scorer writes only aggregate inputs, not the responses.

```sh
python math_experiment.py score --dataset GSM8K --responses /local/only/answers.jsonl
python math_experiment.py summarize --dataset GSM8K benchmark=out/math_benchmark_GSM8K.json gs_hybrid=out/math_external_GSM8K.json
```

In the example, `gs_hybrid` is a label for already obtained results, not a model option; use it only when it accurately describes the supplied records. The summary requires matched dataset selections and a benchmark result. Run `python reproduce.py` for the separately validated, paper-matching Table 1 and GSM8K plot without running models or supplying text. New generation runs are not expected to reproduce archived values bit for bit.
