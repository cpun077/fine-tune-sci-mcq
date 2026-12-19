# Fine-tuning Qwen for science and general knowledge MCQs

This UC Berkeley CS 189 project adapts Qwen2.5-0.5B-Instruct to multiple-choice question answering across science and general knowledge. It combines supervised fine-tuning (SFT) with group relative policy optimization (GRPO), supported by a dataset preparation and evaluation pipeline.

## Results

**Externally graded hidden test:** SFT + GRPO achieved **52.6% accuracy (101/192)** on unseen questions.

**Validation:** On 800 questions, accuracy rose from **23.125% to 48.75%** (a **25.6 percentage-point** improvement), while the invalid-response rate fell from **40% to 0%**. The table below reports validation metrics only.

| Metric | Baseline | SFT + GRPO |
| --- | ---: | ---: |
| Overall accuracy | 23.13% | 48.75% |
| Science accuracy | 28.50% | 53.25% |
| General accuracy | 17.75% | 44.25% |
| Invalid response rate | 40.00% | 0.00% |

See the [baseline](results/baseline/validation/) and [SFT + GRPO](results/70_30_sft_grpo/validation/) artifacts for predictions, detailed metrics, and experiment configuration.

## Methodology

`Load → deduplicate and sample → augment → split → SFT → GRPO → evaluate`

- Load seven benchmark sources; deduplicate questions across splits, sample evaluation sets, and build a stratified training split.
- Generate synthetic distractors and support statements with concurrent API requests and JSONL caches.
- Train on assistant completions with SFT, then apply GRPO using answer-correctness rewards.
- Benchmark the base model and log predictions and accuracy by dataset, subset, augmentation, and answer letter.

The assignment-provided [utility module](src/hw5_utils.py) supplies model, prompting, and evaluation helpers.

## Repository structure

```text
src/data/        Dataset loaders, cleaning, augmentation, and splitting
src/evaluation/  Model evaluation and metrics
src/hw5_utils.py Assignment-provided utilities
notebooks/       SFT and GRPO training notebook
results/         Committed experiment artifacts
data/            Local datasets and generation caches (not tracked)
```

## Reproduction

From the repository root, create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set `SEED=189` in the environment or a local `.env` for sampling and augmentation. Synthetic generation also requires `OPENAI_API_KEY` and incurs API costs. Datasets are not committed: restore the prepared CSVs under `data/`, including `data/eval/aug/` and `data/train/hybrid/`, or generate them using the loaders and preparation modules. The loaders require network access and `data/raw/` to exist; cleaning also expects `data/clean/` to exist.

The following runs the baseline evaluation and **overwrites** its existing validation artifacts:

```bash
python -m src.evaluation.evaluate
```

For training, open [the notebook](notebooks/fine_tune_qwen.ipynb). In Colab, adjust `PROJECT_DIR` to your Drive checkout and use the notebook's `colab_requirements.txt` installation; local notebook training also needs the training dependencies in that file. Model downloads and suitable compute are required.

## Limitations

The hidden test result is externally graded; the baseline comparison uses validation data only. Improved answer-format compliance contributes to the accuracy gain; synthetic data has not been independently checked for semantic correctness. The current notebook and split settings differ from the committed experiment configuration, so running them as-is will not reproduce the reported run.
