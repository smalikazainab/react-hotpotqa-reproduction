[README_react.md](https://github.com/user-attachments/files/36911472/README_react.md)
<p align="center">
  <img src="assets/hero_1.png" alt="ReAct on HotpotQA" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-F0883E" alt="Model">
  <img src="https://img.shields.io/badge/Paper-arXiv%3A2210.03629-B31B1B" alt="Paper">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

> **Think. Search. Observe. Repeat.**

A small-scale reproduction of **ReAct** (Yao et al.) on HotpotQA with an open 7B model on a free GPU, plus an analysis of *why the agent fails*.

```
question -> thought -> search -> observation -> ... -> answer
```

> [!NOTE]
> Small-scale study: a 7B model, 100 questions, my own prompts and Wikipedia tool. Read [Limitations](#limitations) before comparing the numbers with the paper.

## At a glance

| What | Details |
|---|---|
| Methods | Standard, Chain-of-Thought (CoT), Act-only, ReAct |
| Data | 100 random HotpotQA validation questions (seed 42), question-only setting |
| Model | `Qwen2.5-7B-Instruct`, 4-bit, greedy decoding, free Colab T4 |
| Tool | Wikipedia (`Search`, `Lookup`, `Finish`), at most 7 steps |
| Analysis | bootstrap intervals, paired differences, failure breakdown, failed-search split |

## The four methods

| Method | How it works | Exact match |
|---|---|---|
| Standard | Answers directly | 21.0% |
| CoT | Thinks step by step, then answers (no tools) | 26.0% |
| Act-only | Searches Wikipedia without writing its reasoning | 18.0% |
| ReAct | Thinks and searches, step after step | 22.0% |

## Key findings

1. **No method is clearly best at n=100.** All six paired differences have 95% intervals that include zero.
2. **31% of ReAct runs never gave an answer.** The model used all 7 steps without calling `Finish`.
3. **ReAct depends on its searches working.** 38% EM when no search failed, 14% when at least one did. Plain prompting changed much less on the same split.

## Results

| Method | EM (95% interval) | F1 | Paper EM (PaLM-540B) |
|---|---|---|---|
| Standard | 21.0 [13.0, 29.0] | 29.9 | 28.7 |
| CoT | 26.0 [18.0, 35.0] | 35.1 | 29.4 |
| Act-only | 18.0 [11.0, 26.0] | 27.7 | 25.7 |
| ReAct | 22.0 [14.0, 31.0] | 32.6 | 27.4 |

![Exact match by method](results/react_em_overview.png)

The extremes are in the same order as the paper (CoT highest, Act-only lowest), but the differences are within noise.

<details>
<summary>Paired differences in EM (A minus B)</summary>

| Comparison | Difference [95% interval] |
|---|---|
| ReAct - Act-only | +0.040 [-0.050, +0.130] |
| ReAct - Standard | +0.010 [-0.080, +0.100] |
| ReAct - CoT | -0.040 [-0.130, +0.050] |
| CoT - Standard | +0.050 [-0.020, +0.120] |
| CoT - Act-only | +0.080 [-0.020, +0.180] |
| Standard - Act-only | +0.030 [-0.050, +0.120] |

</details>

## Why does ReAct fail?

![EM split by failed-search status](results/react_failed_search_split.png)

| Questions | n | ReAct EM | CoT EM | Standard EM |
|---|---|---|---|---|
| ReAct hit at least one failed search | 66 | 13.6% | 24.2% | 21.2% |
| No failed search | 34 | 38.2% | 29.4% | 20.6% |

> [!IMPORTANT]
> This is an exploratory association, not a proven cause. The groups are defined by ReAct's own run, and the analysis was chosen after seeing the data.

<details>
<summary>Failure breakdown (78 wrong ReAct runs)</summary>

| Group | Count | Details |
|---|---|---|
| Unfinished | 31 | all had a `Could not find` search; 10 repeated the same action; in 8 the gold answer appeared in an observation but the agent did not finish |
| Finished but wrong | 47 | 12 near misses (F1 of at least 0.5); 24 where the gold answer never appeared in any observation |

A "ReAct, then CoT if unfinished" fallback gave the same EM as CoT alone (26.0%).

</details>

## Quick start

```bash
git clone https://github.com/smalikazainab/react-hotpotqa-reproduction.git
cd react-hotpotqa-reproduction
pip install -r requirements.txt
```

| What you want | Command |
|---|---|
| Run all four methods (GPU, resumable) | `python src/run_experiment.py --n-questions 100 --seed 42 --out-dir results` |
| Recompute every number and figure (CPU) | `python src/analyze.py --results-dir results --out-dir results` |

## What's inside

```
react-hotpotqa-reproduction/
|-- src/
|   |-- run_experiment.py        # runs the four methods
|   |-- analyze.py               # statistics, failure analysis, figures
|-- results/
|   |-- standard.jsonl           # predictions
|   |-- cot.jsonl
|   |-- act.jsonl                # predictions + full agent trajectories
|   |-- react.jsonl
|   |-- analysis_summary.json    # every number used in this README
|   |-- react_em_overview.png
|   |-- react_failed_search_split.png
|-- assets/hero.png
|-- requirements.txt
```

## Limitations

- **Small sample.** 100 questions give about ±9 points of uncertainty per method; the group splits (66 and 34) are smaller.
- **Not a like-for-like replication.** Different model, my own prompts (3 to 4 examples instead of 6) and my own Wikipedia wrapper on the live Wikipedia.
- **Prompt tuned on 3 evaluation questions.** The agent loop and prompt were adjusted after looking at 3 of the 100 questions.
- **Exploratory analysis.** The failed-search analysis was not planned in advance.
- **Scripts.** They consolidate the notebook cells that produced the results. `analyze.py` was re-run on the saved results; `run_experiment.py` was not re-run as a standalone script.

## Reference

Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)

## Author

[@smalikazainab](https://github.com/smalikazainab) · Released under the MIT License.
