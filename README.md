[README_react.md](https://github.com/user-attachments/files/36896672/README_react.md)
# ReAct on HotpotQA 🔎

**Does a small language model reason better when it can search Wikipedia?**
A small-scale reproduction of ReAct (Yao et al.) with Qwen2.5-7B on a free GPU, plus a look at why the agent fails.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Model](https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Description

Four methods are compared on the same 100 HotpotQA questions: **Standard** prompting, **Chain-of-Thought (CoT)**, **Act-only** and **ReAct**. The two agent methods can use a Wikipedia tool (`Search`, `Lookup`, `Finish`) for up to 7 steps.

Absolute scores are lower than in the paper (a 7B model instead of PaLM-540B). The goal is to check the qualitative picture and to understand where the agent breaks.

## Table of Contents

1. [Key Findings](#key-findings)
2. [Results](#results)
3. [Why does ReAct fail?](#why-does-react-fail)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Project Structure](#project-structure)
7. [Limitations](#limitations)
8. [Reference](#reference)
9. [Author](#author)

## Key Findings

1. **No method is clearly best at n=100.** All six paired exact-match differences have 95% intervals that include zero.
2. **31% of ReAct runs never gave an answer.** The model used all 7 steps without calling `Finish`.
3. **ReAct depends on its searches working.** It reached 38% EM when no search failed and 14% when at least one did, while plain prompting changed much less on the same split.

## Results

| Method | Exact match (95% interval) | F1 | Paper EM (PaLM-540B) |
|---|---|---|---|
| Standard | 21.0 [13.0, 29.0] | 29.9 | 28.7 |
| CoT | 26.0 [18.0, 35.0] | 35.1 | 29.4 |
| Act-only | 18.0 [11.0, 26.0] | 27.7 | 25.7 |
| ReAct | 22.0 [14.0, 31.0] | 32.6 | 27.4 |

![Exact match by method](results/react_em_overview.png)

The order of the extremes matches the paper (CoT highest, Act-only lowest), but the differences are within noise.

## Why does ReAct fail?

![EM split by failed-search status](results/react_failed_search_split.png)

| Questions | n | ReAct EM | CoT EM | Standard EM |
|---|---|---|---|---|
| ReAct had at least one failed search | 66 | 13.6% | 24.2% | 21.2% |
| No failed search | 34 | 38.2% | 29.4% | 20.6% |

- All 31 unfinished runs had at least one failed search (`Could not find`), and 10 of them repeated the same action.
- Of the 47 runs that finished with a wrong answer, 12 were near misses (F1 of at least 0.5).
- A "ReAct, then CoT if unfinished" fallback gave the same EM as CoT (26.0%).

This is an exploratory association, not a proven cause: the groups are defined by ReAct's own run, and the analysis was chosen after seeing the data.

## Installation

```bash
git clone https://github.com/smalikazainab/react-hotpotqa-reproduction.git
cd react-hotpotqa-reproduction
pip install -r requirements.txt
```

The experiment needs a GPU with about 8 GB of memory (a free Colab T4 works). The analysis runs on a CPU.

## Usage

```bash
# 1. Run the four methods (resumable, saves every answer as it goes)
python src/run_experiment.py --n-questions 100 --seed 42 --out-dir results

# 2. Statistics, failure analysis and figures
python src/analyze.py --results-dir results --out-dir results
```

## Project Structure

```
src/
  run_experiment.py          runs the four methods
  analyze.py                 statistics, failure analysis, figures
results/
  standard.jsonl             predictions
  cot.jsonl
  act.jsonl                  predictions + full agent trajectories
  react.jsonl
  analysis_summary.json      all numbers used in this README
  react_em_overview.png
  react_failed_search_split.png
requirements.txt
```

## Limitations

- **Small sample.** 100 questions give about ±9 points of uncertainty per method; the group splits (66 and 34) are smaller.
- **Not a like-for-like replication.** Different model, my own prompts (3 to 4 examples instead of 6) and my own Wikipedia wrapper on the live Wikipedia.
- **Prompt tuned on 3 evaluation questions.** The agent loop and prompt were adjusted after looking at 3 of the 100 questions.
- **Exploratory analysis.** The failed-search analysis was not planned in advance.
- **Scripts.** They consolidate the notebook cells that produced the results; `analyze.py` was re-run on the saved results, `run_experiment.py` was not re-run as a standalone script.

## Reference

Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023. [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)

## Author

[@smalikazainab](https://github.com/smalikazainab)

Released under the MIT License.
