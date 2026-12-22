"""The canonical Vaani-Benchmark-V1.0 WER evaluation ("approach 3").

A library module: main.py is the command line. evaluate() runs one of two modes:
  inference   Load model, run transcription, score against all references
  score       Score an existing predictions file (skip inference)

Scoring method: for each sample, align the hypothesis against all 3
reference transcriptions independently (word-level alignment via jiwer),
then count a word as deleted only if ALL 3 references agree it's missing,
and substituted/inserted based on per-word agreement across the three
alignments. This is more robust than picking a single reference or taking
the min/best-of-3 WER, since Vaani's 3 transcribers routinely disagree on
punctuation, disfluencies, and borderline word choices — a single noisy
reference shouldn't be able to tank (or inflate) a model's score.

References and hypotheses are cleaned before alignment: bracketed
code-switch glosses (`टाइम {time}`) and punctuation are stripped, matching
how the reference transcriptions were authored.

Code-switched words: each transcription is also built in a Latin version
(`टाइम {time}` -> `time`, latin_form), 6 versions in all. A hypothesis word
matching a transcription's Latin version is scored as that transcriber's
native spelling, so either script is accepted (see approach3_wer). No lookup
tables or transliteration step.

Score mode accepts predictions.json as a flat list / {"predictions": [...]}
(index-aligned to the dataset split, in load order) or as a dict /
{"predictions": {filename: text}} keyed by each row's audio filename
(with or without the .wav extension) — matched by id instead of row order,
robust to split/revision reordering. Missing ids score as empty string.
To score several languages from one file, key it by language first:
{"predictions": {"Hindi": {filename: text}, "Telugu": [...]}}.

languages pick the dataset configs (by default every language in a
language-keyed file); each score is written as <Language>_WER, the task id
the dataset's eval.yaml declares for that config.

"""

import json
import os
import re
import sys
import unicodedata
from collections import Counter

from dotenv import load_dotenv
from jiwer import process_words

load_dotenv()

DATASET_REPO = 'ARTPARK-IISc/Vaani-Benchmark-V1.0'
# The dataset's 50 language configs, in its eval.yaml order (the images config is not a language)
LANGUAGES = [
    'Hindi',
    'Telugu',
    'Malayalam',
    'Mizo',
    'Nepali',
    'Khortha',
    'Bengali',
    'Assamese',
    'Chhattisgarhi',
    'Gujarati',
    'Manipuri',
    'Nyishi',
    'Tamil',
    'English',
    'Idu_Mishmi',
    'Surgujia',
    'Garo',
    'Nagamese',
    'Lotha',
    'Karbi',
    'Odia',
    'Desia',
    'Koya',
    'Sambalpuri',
    'Haryanvi',
    'Kannada',
    'Chakma',
    'Punjabi',
    'Ao',
    'Chakhesang',
    'Angami',
    'Rongmei',
    'Maithili',
    'Konkani',
    'Bajjika',
    'Angika',
    'Marathi',
    'Malvani',
    'Garhwali',
    'Jaipuri',
    'Rajasthani',
    'Marwari',
    'Sikkimese',
    'Urdu',
    'Bhojpuri',
    'Magadhi',
    'Lepcha',
    'Tulu',
    'Santali',
    'Sadri',
]
# lowercase -> config name, so names are matched case-insensitively (str.capitalize breaks Idu_Mishmi)
LANGUAGE_NAMES = {language.lower(): language for language in LANGUAGES}
AUDIO_COLUMN = 'audio'
REFERENCE_COLUMNS = {'v1': 'transcription_v1', 'v2': 'transcription_v2', 'v3': 'transcription_v3'}


def clean_text(text: str) -> str:
    """Strip bracketed glosses/annotations and punctuation, matching how
    Vaani's reference transcriptions are authored (e.g. 'टाइम {time}' -> 'टाइम'),
    and case-fold so that casing is not scored.

    Casing: only the English and Mizo/Nyishi configs are written in a cased
    script at all, and their references are lowercase, so a model that truecases
    its output ("The" for "the") was charged a substitution per capitalised word
    - ~8 WER on English for a truecased model, nothing for one already emitting
    lowercase.

    Punctuation covers each script's own terminators, not only Latin's and the
    Devanagari danda U+0964. A sentence mark the references carry and no model
    emits stays welded to the final word and costs a substitution per sentence:
    Meetei Mayek cheikhei U+ABEB ends all three references of 555 of Manipuri's
    655 segments (~9.7 WER), Ol Chiki mucaad U+1C7E appears 1,076 times in
    Santali (~2.4) and Arabic full stop U+06D4 792 times in Kashmiri. U+ABEC,
    U+AAF0, U+1C7F and the Arabic comma, semicolon and question mark are here
    for the same reason.

    Deliberately NOT stripped: U+00B7, which occurs 676 times in Garo, and
    U+005F. The middle dot is a LETTER in Garo orthography (dal.batgipa), not
    punctuation, and the underscore marks spelled-out acronyms where removing
    it helps a model that writes the letters apart and hurts one that writes
    them joined. Gate on what a mark does in the script, not on its category.

    ZERO WIDTH SPACE U+200B is a word separator, not punctuation, so it becomes
    a space rather than being deleted. It appears in 956 of the Nyishi config's
    959 references, and re's \\s does not match it, so it survived the
    whitespace collapse glued to the following word: ~4 WER on Nyishi.

    Unicode is normalised to NFC. The same letter can be encoded either as one
    code point or as a base plus a combining mark, and the two never compare
    equal: 5.6% of the benchmark's references are not NFC (Bengali 27.6%,
    Hindi 9.5%, Chhattisgarhi 24.1%) while model output is normalised, so the
    word is scored as a substitution although it is identical on screen -
    ~1.9 WER on Bengali, ~1.2 on Chhattisgarhi.

    Text left empty becomes the placeholder 'na', as in the benchmark's own
    scorer, so an empty prediction counts as one error instead of none.
    """
    text = unicodedata.normalize('NFC', (text or '').lower())
    text = re.sub(r'\(.*?\)|\[.*?\]|\{.*?\}|<.*?>|❴.*?❵', '', text)
    text = re.sub(r'[,?.!;:"%\'‘’“”—–\-।꯫꫰᱾᱿۔،؛؟]', '', text)
    text = text.replace('\u200b', ' ')  # ZWSP: a separator \s does not match
    text = re.sub(r'\s+', ' ', text).strip()
    return text or 'na'


GLOSS_RE = re.compile(r'(\S+)\s*\{([A-Za-z]+(?:-[A-Za-z]+)*)\}')


def latin_form(text: str) -> str:
    """The same transcription with each code-switched word written in English:
    'टाइम {time}' -> 'time'. Native-script words without a gloss stay as they
    are, so the two forms of a transcription are token-aligned 1:1.

    A gloss only counts when the word before it is in a non-Latin script: in
    Latin-script configs (Mizo, Nyishi, English, ...) 'word {word}' is some
    other annotation, so their Latin form equals the native one.
    """

    def swap(m):
        word, gloss = m.group(1), m.group(2)
        if any(not ch.isascii() and ch.isalnum() for ch in word):
            return gloss
        return m.group(0)

    return GLOSS_RE.sub(swap, text or '')


def approach3_wer(
    refs1: list[str],
    refs2: list[str],
    refs3: list[str],
    hyps: list[str],
    alts: tuple[list[str], list[str], list[str]] | None = None,
) -> float:
    """3-way reference-aligned WER — see module docstring for the method.

    alts, if given, holds each transcription's Latin form (latin_form, cleaned),
    index-aligned with refs1..3: each transcription in 2 versions, 6 in all.
    Before a hypothesis is aligned against transcription i, any hypothesis word
    that equals a code-switched word of version i's Latin form is replaced by
    the native spelling transcription i used at that position. A model may so
    write a code-switched word in either script, or mix both, and is scored
    against the spelling each transcriber actually chose. Still one alignment
    per transcription, so output with no such word scores exactly as without
    alts.
    """
    total_subs = total_ins = total_dels = total_ref_len = 0
    if alts is None:
        alts = (refs1, refs2, refs3)

    for r1, r2, r3, a1, a2, a3, hyp in zip(refs1, refs2, refs3, *alts, hyps):
        word_errors: dict[int, list[str]] = {}
        deleted_per_ref = []
        hyp_words = hyp.split()

        for ref, alt in ((r1, a1), (r2, a2), (r3, a3)):
            hyp_i = hyp
            if alt != ref:
                native, latin = ref.split(), alt.split()
                if len(native) == len(latin):  # token-aligned 1:1 by construction
                    to_native = {l: n for n, l in zip(native, latin) if l != n}
                    hyp_i = ' '.join(to_native.get(w, w) for w in hyp.split())
            out = process_words(ref, hyp_i)
            hyp_words = out.hypotheses[0]
            ref_words = out.references[0]
            # Multiset, not set: a word the hypothesis drops twice must count twice.
            deleted_words = Counter()
            for chunk in out.alignments[0]:
                if chunk.type == 'equal':
                    for i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                        word_errors.setdefault(i, []).append('correct')
                elif chunk.type == 'insert':
                    for i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                        word_errors.setdefault(i, []).append('insert')
                elif chunk.type == 'substitute':
                    for i in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                        word_errors.setdefault(i, []).append('substitute')
                elif chunk.type == 'delete':
                    deleted_words.update(ref_words[chunk.ref_start_idx : chunk.ref_end_idx])
            deleted_per_ref.append(deleted_words)

        # Counter & keeps each word's minimum count across the 3 references.
        true_deletions = deleted_per_ref[0] & deleted_per_ref[1] & deleted_per_ref[2]
        dels = sum(true_deletions.values())
        subs = sum(1 for labels in word_errors.values() if 'correct' not in labels and 'substitute' in labels)
        ins = sum(
            1
            for labels in word_errors.values()
            if 'correct' not in labels and 'substitute' not in labels and 'insert' in labels
        )

        total_subs += subs
        total_ins += ins
        total_dels += dels
        total_ref_len += dels - ins + len(hyp_words)

    if total_ref_len == 0:
        return float('nan')
    return (total_subs + total_ins + total_dels) / total_ref_len


def run_inference(
    model: str, language: str, split: str, revision: str, device: str, batch_size: int
) -> tuple[dict[str, list[str]], list[str]]:
    """Returns ({ref_key: [str]}, predictions)."""
    try:
        from transformers import pipeline
    except ImportError:
        raise ImportError('transformers not installed. Run: pip install transformers torch') from None

    from datasets import load_dataset

    token = os.environ.get('HF_TOKEN')

    print(f'Loading dataset: {DATASET_REPO} config={language} split={split}')
    ds = load_dataset(DATASET_REPO, language, split=split, token=token)

    print(f'Loading model: {model}')
    asr = pipeline(
        'automatic-speech-recognition',
        model=model,
        revision=revision,
        device=device,
        token=token,
    )

    references = {key: ds[col] for key, col in REFERENCE_COLUMNS.items()}
    audio_arrays = [{'array': s['array'], 'sampling_rate': s['sampling_rate']} for s in ds[AUDIO_COLUMN]]

    print(f'Running inference on {len(audio_arrays)} samples (batch_size={batch_size}) ...')
    outputs = asr(audio_arrays, batch_size=batch_size)
    predictions = [o['text'] for o in outputs]

    return references, predictions


def canonical_language(name: str) -> str:
    """'telugu' -> 'Telugu', 'idu_mishmi' -> 'Idu_Mishmi'; ValueError if it is not one of LANGUAGES."""
    language = LANGUAGE_NAMES.get(name.lower())
    if language is None:
        raise ValueError(f'unknown language {name!r}; choose from {", ".join(LANGUAGES)}')
    return language


def load_predictions(predictions_file: str) -> tuple[str | None, dict[str | None, list | dict]]:
    """Read a predictions file; returns (model, by_language). model is the
    file's top-level "model" field, if it has one. A file keyed by language,
    {"predictions": {"Hindi": {...} | [...], "Telugu": ...}}, gives
    {language: predictions}. A single-language file (a list, or a dict of
    filename -> text) gives {None: predictions}: it does not say its language."""
    with open(predictions_file) as f:
        data = json.load(f)
    model = data.get('model') if isinstance(data, dict) else None
    preds = data.get('predictions', data) if isinstance(data, dict) else data

    # Filename-keyed predictions map to strings; language-keyed ones to a dict or list.
    if isinstance(preds, dict) and preds and all(isinstance(v, (dict, list)) for v in preds.values()):
        return model, {canonical_language(k): v for k, v in preds.items()}
    return model, {None: preds}


def run_score_only(preds_field: list | dict, language: str, split: str) -> tuple[dict[str, list[str]], list[str]]:
    """preds_field is one language's predictions: a list in load order, or a dict
    keyed by audio filename. Returns ({ref_key: [str]}, predictions)."""
    from datasets import Audio, load_dataset

    token = os.environ.get('HF_TOKEN')

    print(f'Loading dataset: {DATASET_REPO} config={language} split={split}')
    ds = load_dataset(DATASET_REPO, language, split=split, token=token)
    references = {key: ds[col] for key, col in REFERENCE_COLUMNS.items()}

    if isinstance(preds_field, dict):
        # id-keyed: matched against each row's audio filename, not row order.
        paths = ds.cast_column(AUDIO_COLUMN, Audio(decode=False))[AUDIO_COLUMN]
        filenames = [os.path.basename(a['path']) for a in paths]
        predictions = []
        missing = []
        for fname in filenames:
            stem = os.path.splitext(fname)[0]
            text = preds_field.get(fname, preds_field.get(stem))
            if text is None:
                missing.append(fname)
                text = ''
            predictions.append(text)
        if missing:
            print(
                f'WARN: {len(missing)}/{len(filenames)} dataset rows had no matching '
                f'prediction (scored as empty), e.g. {missing[:3]}',
                file=sys.stderr,
            )
    else:
        predictions = preds_field
        n_ref = len(next(iter(references.values())))
        if len(predictions) != n_ref:
            raise ValueError(f'predictions ({len(predictions)}) != references ({n_ref})')

    return references, predictions


def score(references: dict[str, list[str]], predictions: list[str]) -> float:
    """Approach-3 WER of predictions against one config's 3 transcriptions, in 6 versions."""
    print('Aligning against all 3 transcriptions, each in native and Latin form (approach 3) ...')
    refs1 = [clean_text(t) for t in references['v1']]
    refs2 = [clean_text(t) for t in references['v2']]
    refs3 = [clean_text(t) for t in references['v3']]
    alts = tuple([clean_text(latin_form(t)) for t in references[k]] for k in ('v1', 'v2', 'v3'))
    hyps = [clean_text(t) for t in predictions]
    return approach3_wer(refs1, refs2, refs3, hyps, alts)


def evaluate(
    model: str | None = None,
    mode: str = 'score',
    predictions_file: str | None = None,
    languages: list[str] | None = None,
    split: str = 'test',
    revision: str = 'main',
    device: str = 'cpu',
    batch_size: int = 8,
    output: str = 'eval_results.json',
    save_predictions: bool = False,
) -> dict:
    """Score a model on one or more language configs, write the results JSON to
    output and return it, with one <Language>_WER key per language.

    mode 'score' reads predictions_file; model defaults to the file's "model"
    field. If the file is keyed by language, the
    default is every language in it, and languages picks a subset; a
    single-language file needs exactly one entry in languages. mode 'inference'
    runs the model through transformers.pipeline (revision, device, batch_size)
    on each of languages, which is then required."""
    languages = list(dict.fromkeys(canonical_language(name) for name in languages or []))

    if mode == 'score':
        if not predictions_file:
            raise ValueError('a predictions file is required in score mode')
        file_model, by_language = load_predictions(predictions_file)
        model = model or file_model
        if None in by_language:
            if len(languages) != 1:
                raise ValueError(f'{predictions_file} is not keyed by language, so name exactly one language for it')
            by_language = {languages[0]: by_language[None]}
        elif languages:
            missing = [name for name in languages if name not in by_language]
            if missing:
                raise ValueError(f'{predictions_file} has no predictions for {", ".join(missing)}')
            by_language = {name: by_language[name] for name in languages}
    elif mode == 'inference':
        if not languages:
            raise ValueError('inference mode needs at least one language')
        by_language = dict.fromkeys(languages)
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'score' or 'inference'")
    if not model:
        raise ValueError('no model name: pass one, or add a "model" field to the predictions file')

    results = {
        'model': model,
        'dataset': DATASET_REPO,
        'split': split,
        'languages': list(by_language),
        'n_samples': {},
    }
    saved_predictions, saved_references = {}, {}
    for language, preds in by_language.items():
        print(f'\n=== {language} ===')
        if mode == 'score':
            references, predictions = run_score_only(preds, language, split)
        else:
            references, predictions = run_inference(model, language, split, revision, device, batch_size)
        task_id = f'{language}_WER'
        results['n_samples'][language] = len(predictions)
        results[task_id] = round(score(references, predictions) * 100, 1)
        print(f'{task_id}: {results[task_id]}')
        if save_predictions:
            saved_predictions[language] = predictions
            saved_references[language] = {k: list(v) for k, v in references.items()}

    if len(by_language) > 1:
        print('\nSummary:')
        for language in by_language:
            print(f'  {language}_WER: {results[f"{language}_WER"]}')

    if save_predictions:
        results['predictions'] = saved_predictions
        results['references'] = saved_references

    with open(output, 'w') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f'\nResults saved to {output}')
    return results
