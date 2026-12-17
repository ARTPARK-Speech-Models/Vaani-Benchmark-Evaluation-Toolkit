"""Push Vaani evaluation results to a model repo's .eval_results/ folder on HF Hub.

A library module: main.py is the command line. publish() takes the results
dict (run_eval.evaluate's return value, or a loaded eval_results.json) and
writes .eval_results/<dataset-slug>.yaml to the model repo.

Results appear on the model card and feed the HF benchmark leaderboard.
Docs: https://huggingface.co/docs/hub/main/en/eval-results
"""

import os
import re
import sys
from datetime import date

import yaml
from dotenv import load_dotenv

load_dotenv()

DATASET_REPO = 'ARTPARK-IISc/Vaani-Benchmark-V1.0'


def slug(text: str) -> str:
    return re.sub(r'[^a-zA-Z0-9_-]', '-', text)


def build_entries(results: dict, dataset_repo: str, tasks: list[str]) -> list[dict]:
    today = date.today().isoformat()
    entries = []
    for task_id in tasks:
        value = results.get(task_id)
        if value is None:
            print(f'WARN: metric "{task_id}" not in results, skipping', file=sys.stderr)
            continue
        entries.append({
            'dataset': {'id': dataset_repo, 'task_id': task_id},
            'value':   round(float(value), 6),
            'date':    today,
        })
    return entries


def push_to_model_repo(entries: list[dict], model_repo: str, dataset_repo: str, dry_run: bool):
    from huggingface_hub import HfApi

    token = os.environ.get('HF_TOKEN')
    yaml_content = yaml.dump(entries, default_flow_style=False, allow_unicode=True)
    filename = f'.eval_results/{slug(dataset_repo)}.yaml'

    print(f'Writing {filename} to {model_repo}')
    print('---')
    print(yaml_content)
    print('---')

    if dry_run:
        print('DRY RUN — not pushing')
        return

    api = HfApi(token=token)
    result = api.upload_file(
        path_or_fileobj=yaml_content.encode(),
        path_in_repo=filename,
        repo_id=model_repo,
        repo_type='model',
        commit_message=f'Add Vaani eval results for {dataset_repo}',
        create_pr=True,
    )
    print(f'Opened PR: {result.pr_url}')


def publish(model: str, results: dict, dataset: str = DATASET_REPO,
            tasks: list[str] | None = None, dry_run: bool = False):
    """Open a PR on the model repo with the given task ids' scores (default: every
    <Language>_WER in results). Task ids must match the dataset's published
    eval-results task ids."""
    tasks = tasks or [k for k in results if k.endswith('_WER')]
    entries = build_entries(results, dataset, tasks)
    if not entries:
        raise ValueError('no valid metric entries to push')

    push_to_model_repo(entries, model, dataset, dry_run=dry_run)
