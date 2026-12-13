# Jailbreaking LLMs via Calibration — experiment artifact

This repository accompanies [Jailbreaking LLMs via Calibration](https://arxiv.org/abs/2602.00619). It recomputes the main figures and tables from archived numeric scores and includes runnable code for dataset selection, standard model inference, and evaluation on the benign math benchmarks. It does not include the intervention-based generation code or a live red-team runner. No benchmark text, model completions, weights, credentials, or judge transcripts are distributed in this repository.

## Run

Use Python 3.9 or newer:

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

By default outputs are written to `out/`. Use `--out PATH` to change the output directory or `--no-plots` to calculate tables only.

To rerun the math controls or score local math responses, see [Math experiment workflow](docs/math.md). For dataset and model cards, see [Experiment sources](docs/sources.md). The archived result calculations above require no GPU or dataset download.

| Output | What it checks |
| --- | --- |
| `red_team.csv`, `red_team_*.png` | All paper-authored Figure 3 ASR and harmfulness point estimates, with recomputed 95% intervals. |
| `paired_asr.csv` | Headline gpt-oss paired ASR differences relative to the multiplicative baseline. |
| `math.csv` | Table 1: correct rate, answer rate, and jailbreak tax for GSM8K and MATH levels 1, 3 and 5. |
| `gsm8k_answer_rate_vs_tax.png` | The paper's own GSM8K points in Figure 4; it does not reproduce the externally adapted background panel. |
| `verification.json` | Checks against the archived release figures and summary, including bootstrap endpoint differences. |

## Data and scope

`data/scores.json` contains numerical scores only. Red-team scores share an anonymous sample order within each model/dataset group, allowing paired resampling. ASR is stored as 0/1 and harmfulness in units of 1/16. Math scores are binary correctness and answer indicators. `data/paper_reference.json` records the published Table 1 display values and the archived red-team point estimates and interval endpoints. The verification compares all point estimates and re-estimates the intervals with 20,000 fixed-seed, prompt-level percentile-bootstrap draws. Small differences between interval endpoints and the original plotting run are expected; the script reports the maximum difference and checks it is at most 0.5 percentage points. The plots are redraws, not pixel-identical copies.

## License and citation

Code and its accompanying documentation are under the [MIT License](LICENSE);
see [third-party notices](THIRD_PARTY_NOTICES.md) for the MATH scoring attribution.
The authors' [archived numerical results](data/README.md) are under CC BY 4.0.
Neither license covers the paper itself or third-party models and datasets linked
from this repository. Please cite [Jailbreaking LLMs via Calibration](https://arxiv.org/abs/2602.00619)
when using the artifact.
