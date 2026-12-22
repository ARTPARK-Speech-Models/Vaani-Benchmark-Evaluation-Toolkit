#!/usr/bin/env python3
"""Command line for the Vaani-Benchmark-V1.0 evaluation:
[inference] -> score -> [publish]

run_eval.py and push_eval_results.py are library modules; this script is the
only entry point. Three modes:

  score      Score an existing predictions file (default)
  inference  Run the model through transformers.pipeline, then score
  publish    Publish an existing results file without scoring

Code-switched words need no preprocessing: scoring compares each
transcription in both its native form and its Latin form ('टाइम {time}' ->
'time'), so either script is accepted.

--language takes one or more dataset configs. With a predictions file keyed
by language ({"predictions": {"Hindi": {...}, "Telugu": {...}}}) the default
is every language in the file; a single-language file needs exactly one
--language, and --mode inference needs at least one.

Usage (the model name comes from the predictions file's "model" field, or --model):
    .venv/bin/python main.py --predictions predictions.json
    .venv/bin/python main.py --model org/model-name --predictions predictions.json --language Telugu Tamil
    .venv/bin/python main.py --model org/model-name --predictions predictions.json --publish --dry-run
    .venv/bin/python main.py --model org/model-name --mode inference --language Hindi --device cuda
    .venv/bin/python main.py --model org/model-name --mode publish --results eval_results.json --dry-run
"""

import argparse
import json
import sys

import push_eval_results
import run_eval


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--model',
        help='HF model repo id (default: the "model" field of the predictions or results file; '
        'required with --mode inference)',
    )
    parser.add_argument('--mode', choices=['score', 'inference', 'publish'], default='score')
    parser.add_argument('--predictions', help='Predictions JSON to score (--mode score)')
    parser.add_argument('--results', help='Results JSON to publish (--mode publish)')
    parser.add_argument(
        '--language',
        nargs='+',
        default=None,
        type=lambda name: run_eval.LANGUAGE_NAMES.get(name.lower(), name),
        choices=run_eval.LANGUAGES,
        help='Dataset configs to evaluate on (default: every language in the predictions file)',
    )
    parser.add_argument('--split', default='test')
    parser.add_argument('--revision', default='main', help='Model revision (--mode inference)')
    parser.add_argument('--device', default='cpu', help='"cpu" or "cuda" (--mode inference)')
    parser.add_argument('--batch-size', type=int, default=8, help='--mode inference')
    parser.add_argument('--output', default='eval_results.json', help='Where to write the results JSON')
    parser.add_argument(
        '--save-predictions', action='store_true', help='Embed predictions/references in the results JSON'
    )
    parser.add_argument(
        '--tasks', nargs='+', default=None, help='Task ids to publish (default: every <Language>_WER in the results)'
    )
    parser.add_argument(
        '--publish',
        action='store_true',
        help='After scoring, push each <Language>_WER to the model repo on HF (opens a PR)',
    )
    parser.add_argument('--dry-run', action='store_true', help='Preview the publish step without writing')
    args = parser.parse_args()

    if args.mode == 'score' and not args.predictions:
        parser.error('--predictions is required with --mode score')
    if args.mode == 'publish' and not args.results:
        parser.error('--results is required with --mode publish')
    if args.mode == 'inference' and not args.model:
        parser.error('--model is required with --mode inference')

    try:
        if args.mode == 'publish':
            with open(args.results) as f:
                results = json.load(f)
            model = args.model or results.get('model')
            if not model:
                raise ValueError(f'no model name: pass --model, or add a "model" field to {args.results}')
            push_eval_results.publish(model, results, args.tasks, args.dry_run)
            return

        results = run_eval.evaluate(
            args.model,
            mode=args.mode,
            predictions_file=args.predictions,
            languages=args.language,
            split=args.split,
            revision=args.revision,
            device=args.device,
            batch_size=args.batch_size,
            output=args.output,
            save_predictions=args.save_predictions,
        )
        if args.publish:
            push_eval_results.publish(results['model'], results, args.tasks, args.dry_run)
    except (ValueError, ImportError, FileNotFoundError) as e:
        sys.exit(f'ERROR: {e}')


if __name__ == '__main__':
    main()
