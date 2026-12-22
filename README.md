# Vaani Benchmark Evaluation Toolkit

Evaluate an ASR (speech-to-text) model against
[`ARTPARK-IISc/Vaani-Benchmark-V1.0`](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0)
— 28,047 speech segments (~45.5 hours) in 50 languages, one dataset config
per language (see [Languages](#languages)), each with 3 independent human
transcriptions — and publish the score to the model's HF card via the
standard
[HF eval-results](https://huggingface.co/docs/hub/main/en/eval-results)
mechanism.

## Languages

The 50 dataset configs, in the dataset's `eval.yaml` order:

Hindi, Telugu, Malayalam, Mizo, Nepali, Khortha, Bengali, Assamese,
Chhattisgarhi, Gujarati, Manipuri, Nyishi, Tamil, English, Idu_Mishmi,
Surgujia, Garo, Nagamese, Lotha, Karbi, Odia, Desia, Koya, Sambalpuri,
Haryanvi, Kannada, Chakma, Punjabi, Ao, Chakhesang, Angami, Rongmei,
Maithili, Konkani, Bajjika, Angika, Marathi, Malvani, Garhwali, Jaipuri,
Rajasthani, Marwari, Sikkimese, Urdu, Bhojpuri, Magadhi, Lepcha, Tulu,
Santali, Sadri.

Per-language segment, speaker and hour counts are on the
[dataset card](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0).

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # fill in HF_TOKEN (write access needed only for the final publish step)
```

**Already have `predictions.json`** (your own model, your own inference
script — see [1. Get predictions](#1-get-predictions))?
`main.py` scores it, and can publish in the same command:

```bash
.venv/bin/python main.py --predictions predictions.json --publish
# --dry-run previews the publish step without writing anything
```

`main.py` is the only command; `run_eval.py` and `push_eval_results.py`
are library modules it imports. It scores every language in your
predictions file (see [1. Get predictions](#1-get-predictions)); pass one or
more dataset config names with `--language` to score only those (any of
the [Languages](#languages); case-insensitive, so `idu_mishmi` works). Each score is reported and published as
`<Language>_WER`. The model name comes from the predictions file's
`"model"` field; `--model org/model-name` overrides it.

**No predictions.json yet, and your model loads through a plain
`transformers.pipeline` call?** `--mode inference` runs inference and
scoring together:

```bash
.venv/bin/python main.py --model org/model-name --mode inference --language Hindi Telugu --publish
```

Without `--publish`, scoring only writes `eval_results.json`; publish it
later with `--mode publish` (see [3. Publish](#3-publish)).

### 1. Get predictions

Not included — every ASR model has a different loading/inference API.
Load `datasets.load_dataset("ARTPARK-IISc/Vaani-Benchmark-V1.0",
"Hindi", split="test")` (or another language's config), run your model over the `audio` column, and write
`predictions.json`. For several languages in one file, key it by
language first, with each language's predictions in one of the two shapes
below:

```json
{"model": "org/model-name",
 "predictions": {"Hindi": {"<filename>": "text", ...}, "Telugu": {...}}}
```

`"model"` is the HF repo the score is published to; leave it out and pass
`--model` instead.

A file for a single language can also use one of the shapes directly, but
then nothing in it says which language it is, so pass exactly one
`--language`. The two shapes (auto-detected):

- **Dict, keyed by audio filename** (`dataset[i]["audio"]["path"]`, with or
  without the `.wav` extension) — matched by id against the dataset instead
  of row order, so it's safe even if your inference ran out of order. Any
  dataset row with no matching key scores as an empty prediction (a printed
  warning tells you how many). Recommended shape — see
  `predictions.example.json`.
- **List, index-aligned** — `predictions[i]` is your model's transcription
  of `dataset[i]["audio"]`, either a bare list or `{"predictions": [...]}`.
  Only correct if you scored the dataset in its default load order and
  didn't reshuffle/filter it — no example file, prefer the id-keyed shape
  above.

`predictions.example.json` is a 5-entry shape demo, not runnable as-is
— a real file has one entry per row in the test split (5,050 for Hindi).
Its second entry writes the code-switched word in Latin script
(`मुझे time नहीं पता`): that's fine, since scoring accepts either script
(see [2. Score](#2-score)).

`main.py --mode inference` does this automatically for models that
load through a generic `transformers.pipeline('automatic-speech-recognition', ...)`
call — useful flags: `--device cuda`, `--batch-size`, `--revision`. It runs
inference and scoring together, so if you use it you can skip straight to
step 2.

### 2. Score

```bash
.venv/bin/python main.py --predictions predictions.json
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

Writes `eval_results.json` with one `<Language>_WER` field per language
scored (the method is the same for every language).

### 3. Publish

```bash
.venv/bin/python main.py --mode publish --results eval_results.json   # model from the file, or --model
# --dry-run to preview the YAML without writing anything
# or score and publish in one go: add --publish to the scoring command
```

Opens a **PR** on the **model** repo adding
`.eval_results/ARTPARK-IISc-Vaani-Benchmark-V1-0.yaml` — never commits
straight to main, so no write access needed, only a valid `HF_TOKEN`. Still
externally visible once opened: dry-run first, and don't run it against a
repo you don't intend to actually publish a score to.
