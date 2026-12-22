# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Scripts to score an ASR model on the HF dataset `ARTPARK-IISc/Vaani-Benchmark-V1.0` (one config per language, `test` split, 3 human references per row in `transcription_v1..v3`) and publish the score to the model's HF card via `.eval_results/`. README.md is the user-facing spec; keep it in sync when behaviour changes.

## Setup / commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # HF_TOKEN, loaded via python-dotenv

# main.py is the only CLI
.venv/bin/python main.py --predictions predictions.json [--model org/m] [--language Hindi Telugu] [--publish --dry-run]
.venv/bin/python main.py --model org/m --mode inference --language Hindi --device cuda   # transformers.pipeline models only
.venv/bin/python main.py --mode publish --results eval_results.json --dry-run
```

No test suite, linter or build. Scoring downloads the dataset from HF, so every real run needs network (and `HF_TOKEN` if the dataset is gated). `predictions.example.json` is a 5-entry shape demo; it will not score against a full split.

## Architecture

`main.py` is the only command line. `run_eval.py` and `push_eval_results.py` are library modules with no CLI or `main()`: `main.py` imports them and calls `run_eval.evaluate(...)` and `push_eval_results.publish(...)`. Library code raises `ValueError` and similar instead of calling `sys.exit`; `main.py` turns those into an `ERROR:` exit.

- **`run_eval.py`**: loads the dataset config, aligns predictions, cleans text, computes "approach 3" WER, for each language, writes `eval_results.json` with one `<Language>_WER` key per language (percent, 1 decimal) and returns the same dict. Inference mode runs `transformers.pipeline` itself and never writes a predictions file.
- **`push_eval_results.py`**: writes `.eval_results/ARTPARK-IISc-Vaani-Benchmark-V1-0.yaml` to the model repo as a **PR** (`create_pr=True`). This is externally visible: always `--dry-run` unless the user explicitly wants to publish.

### Invariants that span files

- **Model name**: from the predictions file's top-level `"model"` (or the results file's, in publish mode); `--model` overrides it, and inference mode requires it.
- **One dataset only**: `DATASET_REPO` in `run_eval.py` is the single source (`push_eval_results.py` imports it). No function or CLI flag takes a dataset; don't add one back.
- **Predictions file shape** (`run_eval.py`, `load_predictions`): optionally keyed by language first (`{"predictions": {"Hindi": ..., "Telugu": ...}}`); a language-keyed dict is told apart from a filename-keyed one because its values are dicts/lists, not strings. Without `--language` every language in such a file is scored; a single-language file needs exactly one `--language`, and inference mode needs at least one. Per language: bare list, bare dict, or either wrapped as `{"predictions": ...}`. A dict is keyed by audio filename (`basename(audio.path)`, with or without `.wav`) and matched by id; missing ids score as empty. A list must be index-aligned to load order and the same length as the split.
- **Task id** `<Language>_WER` must match the dataset's own eval.yaml task ids. `evaluate()` builds one per language (`canonical_language`: case-insensitive lookup in `LANGUAGE_NAMES`, not `str.capitalize`, which would break `Idu_Mishmi`; the same lookup applies to `main.py --language` and every language key in the file); `publish()` defaults to every `*_WER` key in the results.
- **Scoring must match the benchmark's official scorer.** `clean_text` strips bracketed glosses and punctuation (including script-specific marks such as `।`) and maps empty text to a placeholder, so an empty prediction counts as an error. Its docstring records why each rule exists. Each one is backed by per-config evidence, so keep that pattern when adding rules. `approach3_wer` aligns the hypothesis against each of the 3 references with `jiwer.process_words`: a deletion counts only if all 3 references agree on it; a hypothesis word is a substitution or insertion only if no alignment marks it correct. Treat changes here as changing published numbers.
- **`LANGUAGES` in `run_eval.py`** lists the dataset's 50 published configs (its eval.yaml order); scoring a newly published config needs it added there and in README's Languages list.

### Code-switched words (6 reference versions)

No lookup tables. `latin_form()` turns each transcription into its Latin version by replacing `native {english}` with `english` (only when the word before the braces is non-Latin script, so Latin-script configs are unaffected); the two versions are token-aligned 1:1. In `approach3_wer`, before aligning against transcription i, hypothesis words equal to a code-switched token of version i's Latin form are mapped to version i's native token at that position, then one alignment per transcription runs as before. Do not add extra alignments per version: a second alignment per transcription lets the "correct in any alignment" union forgive errors in garbage output that contains no Latin at all (seen: pingala Telugu -1.5 WER from 109 clips with no Latin words).
