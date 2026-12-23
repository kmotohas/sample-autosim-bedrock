"""Batch entrypoint: search a train/validation application; never enumerate the data prefix."""
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from build_app import DATASET, build

MODELS = {'claude-opus': 'global.anthropic.claude-opus-5-5',
          'claude-fable': 'us.anthropic.claude-fable-5-2',
          'codex-astra': 'global.openai.gpt-6.2-astra'}


# Agents served by a geographic profile outside the job's Region call that Region's bedrock-runtime
# (reached through a cross-Region VPC endpoint). Fable 5.2 runs on the US profile, where the account's
# data-retention mode permits it; the job Region (ap-northeast-1) stays at its default.
REGIONS = {'claude-fable': 'us-east-1'}


def configure(agent, region, effort, app, home):
    model = MODELS[agent]
    region = REGIONS.get(agent, region)
    harness = agent.split('-')[0]
    if effort not in ('low', 'medium', 'high', 'xhigh'):
        raise ValueError('unsupported effort')
    if harness == 'codex':
        config = home / '.codex/config.toml'
        config.parent.mkdir(mode=0o700, exist_ok=True)
        config.write_text(f'model = "{model}"\nmodel_provider = "amazon-bedrock-runtime"\n'
                          f'service_tier = "ultrafast"\nmodel_reasoning_effort = "{effort}"\n'
                          f'[model_providers.amazon-bedrock-runtime.aws]\nregion = {json.dumps(region)}\n')
    else:
        config = home / '.claude/settings.json'
        settings = json.loads(config.read_text())
        for slot in ('MODEL', 'DEFAULT_OPUS_MODEL', 'DEFAULT_SONNET_MODEL', 'DEFAULT_HAIKU_MODEL', 'SMALL_FAST_MODEL'):
            settings['env']['ANTHROPIC_' + slot] = model
        settings['env']['AWS_REGION'] = region
        config.write_text(json.dumps(settings, indent=2))
    (app / 'agent.yaml').write_text(f'agent:\n  harness: {harness}\n  model: {model}\n  effort: {effort}\n'
                                    'secret_env: [AWS_CONTAINER_CREDENTIALS_RELATIVE_URI]\n')
    return harness, model


def prefix(uri):
    parsed = urlsplit(uri)
    if parsed.scheme != 's3' or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError('expected an s3://bucket/prefix URI')
    path = parsed.path.strip('/')
    return parsed.netloc, path + '/' if path else ''


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def telemetry(bundle):
    calls = records(bundle / 'call_usage.jsonl')
    # Some calls (e.g. a timed-out agent call) record no usage; sum the rest and count the gaps.
    keys = ('cachedInputTokens', 'inputTokens', 'outputTokens')
    counted = [call for call in calls if all(call.get(key) is not None for key in keys)]
    def total(key):
        return sum(call[key] for call in counted) if counted else None
    cached, inputs = total('cachedInputTokens'), total('inputTokens')
    return {'usageCalls': len(calls), 'usageCallsWithoutTokens': len(calls) - len(counted),
            'tokens': {'cachedInput': cached, 'output': total('outputTokens'),
            'uncachedInput': inputs - cached if cached is not None and inputs is not None else None},
            'iterationTimesMs': [{'iteration': event['iteration'], **event['timingMs']}
                                 for event in records(bundle / 'trace.jsonl') if event.get('timingMs')]}


def main():
    import runner as legacy
    agent = os.environ['AGENT']
    if agent not in MODELS:
        raise ValueError('unknown AGENT')
    size, iterations = int(os.environ['TRAIN_SIZE']), int(os.getenv('ITERATIONS', '20'))
    if size < 1 or not 0 < iterations <= 50:
        raise ValueError('expected positive training size and 1..50 iterations')
    effort = os.getenv('AGENT_EFFORT', 'high')
    objective = os.getenv('OBJECTIVE', 'main')
    source, source_key = prefix(os.environ['DATA_URI'])
    bucket, key = prefix(os.environ['OUT_URI'])
    project = legacy.WORK / 'project'
    app, bundle = project / 'autosim', legacy.WORK / 'runs' / DATASET
    project.mkdir(parents=True)
    bundle.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(project)], check=True)
    with TemporaryDirectory(dir=project) as temp:
        stage = Path(temp)
        for name in ('train_pool.npz', 'val.npz', 'condition_order.json'):
            legacy.s3.download_file(source, source_key + name, str(stage / name))
        order = stage / 'condition_order.json'
        selected = json.loads(order.read_text())[:size]
        order_hash = hashlib.sha256(order.read_bytes()).hexdigest()
        build(stage / 'train_pool.npz', stage / 'val.npz', order, size, app, legacy.WORK / 'data' / DATASET, objective)
    harness, model = configure(agent, os.environ['AWS_REGION'], effort, app, legacy.HOME)
    isolated = subprocess.run(['bwrap', '--ro-bind', '/', '/', '--unshare-net', 'true'], capture_output=True)
    versions = {tool: subprocess.check_output([tool, '--version'], text=True).strip()
                for tool in ('autosim', harness, 'node')}
    versions['python'] = platform.python_version()
    stop = threading.Event()
    watcher = threading.Thread(target=legacy.status_uploader, daemon=True, args=(bucket, bundle, key+'status.json', stop))
    watcher.start()
    start = time.monotonic()
    try:
        code = subprocess.run(['autosim', 'run', '--app', str(app), '--datasets', DATASET, '--iterations',
                               str(iterations), '--simulation-lang', 'python', '--kb', str(bundle / 'kb.sqlite')],
                              cwd=project).returncode
    finally:
        stop.set()
        watcher.join()
    manifest = dict(agent=agent, objective=objective, model=model, tier='ultrafast' if harness == 'codex' else None,
                    effort=effort, iterations=iterations, trainSize=size, conditionIds=selected,
                    orderSha256=order_hash, versions=versions, autosimExitCode=code,
                    searchSeconds=time.monotonic()-start, agentIsolation='container-only' if isolated.returncode else 'bwrap',
                    **telemetry(bundle))
    path = bundle / 'job-manifest.json'
    path.write_text(json.dumps(manifest, indent=2))
    legacy.s3.upload_file(str(path), bucket, key + path.name)
    if (bundle / 'status.json').exists():
        legacy.s3.upload_file(str(bundle / 'status.json'), bucket, key + 'status.json')
    legacy.upload_tree(bucket, bundle, key+'run/')
    legacy.upload_tree(bucket, app, key+'app/')
    return code


if __name__ == '__main__':
    raise SystemExit(main())
