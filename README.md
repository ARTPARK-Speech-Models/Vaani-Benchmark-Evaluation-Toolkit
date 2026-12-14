# Vaani Benchmark Evaluation Toolkit

Evaluate an ASR (speech-to-text) model against
[`ARTPARK-IISc/Vaani-Benchmark-V1.0`](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0)
— 14,848 speech segments in 14 languages (one dataset config per language:
Hindi, Telugu, Malayalam, Mizo, Nepali, Khortha, Bengali, Assamese,
Chhattisgarhi, Gujarati, Manipuri, Nyishi, Tamil, English), each with 3
independent human transcriptions — and publish the score to the model's HF
card via the standard
[HF eval-results](https://huggingface.co/docs/hub/main/en/eval-results)
mechanism.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in HF_TOKEN (write access needed only for the final publish step)
```

**Already have `predictions.json`** (your own model, your own inference
script — see [1. Get predictions](#1-get-predictions))?
`main.py` chains scoring + publishing in one command:

```bash
.venv/bin/python main.py --model org/model-name --predictions predictions.json --publish
# --dry-run previews the publish step without writing anything
```

Every script defaults to the Hindi config. For any other language, pass the
dataset config name with `--language` (`main.py` and `run_eval.py` both
take it): Telugu, Malayalam, Mizo, Nepali,
Khortha, Bengali, Assamese, Chhattisgarhi, Gujarati, Manipuri, Nyishi, Tamil
or English. The score is reported and published as `<Language>_WER`.

**No predictions.json yet, and your model loads through a plain
`transformers.pipeline` call?** `run_eval.py --mode inference` runs
inference and scoring together:

```bash
.venv/bin/python run_eval.py --model org/model-name --mode inference
.venv/bin/python push_eval_results.py --model org/model-name --results eval_results.json
```

Either way, each underlying script (`run_eval.py`, `push_eval_results.py`) still runs standalone if you want
to inspect intermediate output or only run part of the pipeline — see
below.

### 1. Get predictions

Not included — every ASR model has a different loading/inference API.
Load `datasets.load_dataset("ARTPARK-IISc/Vaani-Benchmark-V1.0",
"Hindi", split="test")` (or another language's config), run your model over the `audio` column, and write
`predictions.json` in one of two shapes (`run_eval.py` auto-detects which
one you gave it):

- **Dict, keyed by audio filename** (`dataset[i]["audio"]["path"]`, with or
  without the `.wav` extension) — matched by id against the dataset instead
  of row order, so it's safe even if your inference ran out of order. Any
  dataset row with no matching key scores as an empty prediction (a printed
  warning tells you how many). Recommended shape — see
  `predictions.example.json` (`{"predictions": {filename: text}}`).
- **List, index-aligned** — `predictions[i]` is your model's transcription
  of `dataset[i]["audio"]`, either a bare list or `{"predictions": [...]}`.
  Only correct if you scored the dataset in its default load order and
  didn't reshuffle/filter it — no example file, prefer the id-keyed shape
  above.

`predictions.example.json` is a 5-entry shape demo, not runnable as-is
— a real file has one entry per row in the test split (5,050 for Hindi).

`run_eval.py --mode inference` does this automatically for models that
load through a generic `transformers.pipeline('automatic-speech-recognition', ...)`
call — useful flags: `--device cuda`, `--batch-size`, `--revision`. It runs
inference and scoring together, so if you use it you can skip straight to
step 2.

### 2. Score

```bash
.venv/bin/python run_eval.py --model org/model-name --mode score --predictions predictions.json
```

Computes **`Hindi_WER`**, chosen over a simpler single-reference or
best-of-3 WER because Vaani's 3 transcribers routinely disagree on
punctuation, disfluencies, and borderline word choices — a single noisy
reference shouldn't be able to tank (or inflate) a model's score:

1. Build **two versions of each of the 3 transcriptions**, on the fly.
   Transcribers write a code-switched English word in the native script
   with the English in braces (`टाइम {time}`). The native version drops
   the braces (`टाइम`); the Latin version keeps the English instead
   (`time`). Bracketed noise tags and punctuation are stripped from both,
   and from the hypothesis.
2. Align the hypothesis against each of the 3 transcriptions independently
   (word-level alignment via `jiwer`). Before each alignment, a hypothesis
   word that matches a code-switched word of that transcription's Latin
   version is mapped to the native spelling that transcriber used, so a
   model can write code-switched words in either script, or mix both,
   without penalty. Output with no such words scores exactly as against
   the 3 native versions alone. No lookup tables are involved; all of it
   comes from the clip's own references.
3. A hypothesis word counts as a **deletion** only if *all 3* references
   agree it's missing; substitutions/insertions are counted per-word based
   on agreement across the three alignments.
4. `Hindi_WER = (substitutions + insertions + deletions) / total_ref_len`,
   summed across the whole split.

A model whose output is **mostly Latin script** in a non-Latin
language is usually translating or defaulting to English rather than
transcribing; its WER will be near-meaningless, so consider excluding it.

Writes `eval_results.json` with the `Hindi_WER` field (`<Language>_WER`
with `--language`; the method is the same for every language).

### 3. Publish

```bash
.venv/bin/python push_eval_results.py --model org/model-name --results eval_results.json
# --dry-run to preview the YAML without writing anything
```

Opens a **PR** on the **model** repo adding
`.eval_results/ARTPARK-IISc-Vaani-Benchmark-V1-0.yaml` — never commits
straight to main, so no write access needed, only a valid `HF_TOKEN`. Still
externally visible once opened: dry-run first, and don't run it against a
repo you don't intend to actually publish a score to.
