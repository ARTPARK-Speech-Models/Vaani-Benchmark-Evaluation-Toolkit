# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Scripts to score an ASR model on the HF dataset `ARTPARK-IISc/Vaani-Benchmark-V1.0` (one config per language, `test` split, 3 human references per row in `transcription_v1..v3`) and publish the score to the model's HF card via `.eval_results/`. README.md is the user-facing spec; keep it in sync when behaviour changes.

## Setup / commands

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env    # HF_TOKEN, loaded via python-dotenv

# full pipeline: transliterate -> score -> (publish)
.venv/bin/python main.py --model org/m --predictions predictions.json [--language Telugu] [--publish --dry-run]

# individual steps
.venv/bin/python transliterate_predictions.py predictions.json --language telugu   # rewrites file in place unless --output
.venv/bin/python run_eval.py --model org/m --mode score --predictions predictions.json --language Telugu
.venv/bin/python run_eval.py --model org/m --mode inference --device cuda          # transformers.pipeline models only
.venv/bin/python push_eval_results.py --model org/m --results eval_results.json --dry-run
```

No test suite, linter or build. Scoring downloads the dataset from HF, so every real run needs network (and `HF_TOKEN` if the dataset is gated). `predictions.example.json` is a 5-entry shape demo; it will not score against a full split.

## Architecture

Three standalone scripts; `main.py` only chains them through `subprocess` with `sys.executable`, so each must stay runnable on its own.

- **`transliterate_predictions.py`**: replaces Latin-script words (regex `[A-Za-z]+(-[A-Za-z]+)*`, matched lowercase, exact match only) with native-script spellings from a lookup. Hindi uses root `vaani_en_deva_lookup.json`; other languages use `lookups/vaani_<lang>_lookup.json`, merged with `lookups/vaani_<lang>_lookup_extra.json` where the mined table wins on conflicts. No table means a Latin-script language (Mizo, Nyishi, English) and the file is left unchanged.
- **`run_eval.py`**: loads the dataset config, aligns predictions, cleans text, computes "approach 3" WER and writes `eval_results.json` with key `<Language>_WER` (percent, 1 decimal). `--mode inference` runs `transformers.pipeline` itself and never writes a predictions file, so transliteration does not apply.
- **`push_eval_results.py`**: writes `.eval_results/ARTPARK-IISc-Vaani-Benchmark-V1-0.yaml` to the model repo as a **PR** (`create_pr=True`). This is externally visible: always `--dry-run` unless the user explicitly wants to publish.

### Invariants that span files

- **Predictions file shape** is shared by `run_eval.py` and `transliterate_predictions.py`: bare list, bare dict, or either wrapped as `{"predictions": ...}`. A dict is keyed by audio filename (`basename(audio.path)`, with or without `.wav`) and matched by id; missing ids score as empty. A list must be index-aligned to load order and the same length as the split.
- **Task id** `<Language>_WER` must match the dataset's own eval.yaml task ids. `run_eval.py` builds it from `--language` (`str.capitalize`, validated against `LANGUAGES`); `main.py` passes `--tasks` with `.capitalize()` to the publisher. Language case differs by script: `transliterate_predictions.py` lowercases for file lookup, while `run_eval.py` capitalizes. Keep both working when touching `--language`.
- **Scoring must match the benchmark's official scorer.** `clean_text` strips bracketed glosses and punctuation (including script-specific marks such as `।`) and maps empty text to a placeholder, so an empty prediction counts as an error. Its docstring records why each rule exists. Each one is backed by per-config evidence, so keep that pattern when adding rules. `approach3_wer` aligns the hypothesis against each of the 3 references with `jiwer.process_words`: a deletion counts only if all 3 references agree on it; a hypothesis word is a substitution or insertion only if no alignment marks it correct. Treat changes here as changing published numbers.
- **`LANGUAGES` in `run_eval.py`** lists the 14 published configs. `lookups/` also has tables for unpublished configs (Desia, Haryanvi, Kannada, Koya, Odia, Sambalpuri, Surgujia); scoring those needs them added to `LANGUAGES` once the configs exist on HF.

### Lookup tables

Flat JSON `{english_lowercase: native_script}`. Main tables are **corpus-derived only**: mined from each language's reference transcriptions via the `native {english}` gloss pattern, deliberately with no dictionary additions. The `_extra.json` files are the single exception: rule-based spellings for loanwords that appear in model outputs but never in references. The mining script is not in this repo.
