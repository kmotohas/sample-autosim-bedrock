"""Submit experiment jobs to AWS Batch (docs/experiment-plan.md, docs/exp/interface.md).

Usage examples (EXP = experiment id, e.g. smoke or v1):
  python3 scripts/exp_jobs.py inputs EXP test_id val
  python3 scripts/exp_jobs.py search EXP --agent codex-astra --train-size 38 --iterations 10 --label sel-astra-1
  python3 scripts/exp_jobs.py nn-train EXP --model unet --train-size 38 --seed 0 --lr 1e-4 --label unet-38-s0
  python3 scripts/exp_jobs.py nn-predict EXP --label unet-38-s0 --split test_id
  python3 scripts/exp_jobs.py program EXP --label sel-astra-1 --train-size 38 --split val
  python3 scripts/exp_jobs.py baseline EXP --method persistence --split test_id
  python3 scripts/exp_jobs.py score EXP --method nn --label unet-38-s0 --split test_id
  python3 scripts/exp_jobs.py status JOB_ID...
Prints one job id per submission. Only AWS CLI calls; credentials come from the environment.
"""
import argparse
import json
import re
import subprocess
import sys

REGION = 'ap-northeast-1'
STACK = 'AutoSimAeroStack'
SAFE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$')
SPLITS = ('train_pool', 'val', 'test_id', 'test_ood_slant', 'test_ood_speed')


def aws(*args):
    out = subprocess.run(['aws', '--region', REGION, *args, '--output', 'json'], check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out) if out.strip() else None


def outputs():
    stack = aws('cloudformation', 'describe-stacks', '--stack-name', STACK)['Stacks'][0]
    return {o['OutputKey']: o['OutputValue'] for o in stack['Outputs']}


def safe(value):
    if not SAFE.fullmatch(str(value)):
        raise SystemExit(f'unsafe identifier: {value!r}')
    return str(value)


OPTS = {}


def submit(name, queue, definition, env, depends=(), array=None, timeout=None, memory_gib=None):
    overrides = {'environment': [{'name': k, 'value': str(v)} for k, v in env.items()]}
    memory_gib, timeout = memory_gib or OPTS.get('memory_gib'), timeout or OPTS.get('timeout')
    resources = []
    if memory_gib:
        resources.append({'type': 'MEMORY', 'value': str(int(memory_gib * 1024))})
    if OPTS.get('vcpus'):
        resources.append({'type': 'VCPU', 'value': str(OPTS['vcpus'])})
    if resources:
        overrides['resourceRequirements'] = resources
    args = ['batch', 'submit-job', '--job-name', safe(name)[:128], '--job-queue', queue,
            '--job-definition', definition, '--container-overrides', json.dumps(overrides)]
    if depends:
        args += ['--depends-on', json.dumps([{'jobId': j} for j in depends])]
    if array:
        args += ['--array-properties', json.dumps({'size': array})]
    if timeout:
        args += ['--timeout', json.dumps({'attemptDurationSeconds': int(timeout)})]
    job = aws(*args)['jobId']
    print(job, flush=True)
    return job


def reported_candidate(run_uri):
    """S3 URI of the reported version's candidate.py, read from the run bundle's summary.md."""
    text = subprocess.run(['aws', '--region', REGION, 's3', 'cp', run_uri + 'summary.md', '-'],
                          check=True, capture_output=True, text=True).stdout
    match = re.search(r'program: \[(attempts/[0-9a-f-]{36}/candidate\.py)\]', text)
    if not match:
        raise SystemExit(f'no reported program in {run_uri}summary.md')
    return run_uri + match.group(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command')
    p.add_argument('exp', nargs='?')
    p.add_argument('rest', nargs='*')
    for flag in ('agent', 'label', 'model', 'method', 'split', 'variant', 'candidate'):
        p.add_argument('--' + flag)
    for flag in ('train-size', 'iterations', 'seed'):
        p.add_argument('--' + flag, type=int)
    p.add_argument('--lr')
    p.add_argument('--objective', choices=('main', 'e6'), default='main')
    p.add_argument('--upstream-h', choices=(2, 8, 16), type=int)
    p.add_argument('--with-timing', action='store_true')
    p.add_argument('--width', type=int)
    p.add_argument('--effort', default='high')
    p.add_argument('--memory-gib', type=float)
    p.add_argument('--depends', nargs='*', default=[])
    p.add_argument('--ec2', action='store_true', help='search: large-disk EC2 queue (TRAIN_SIZE 384)')
    p.add_argument('--timeout-hours', type=float, help='attempt timeout override')
    p.add_argument('--vcpus', type=int, help='vCPU override (Fargate: must pair with a valid memory size)')
    a = p.parse_args()
    OPTS.update(memory_gib=a.memory_gib, vcpus=a.vcpus,
                timeout=int(a.timeout_hours * 3600) if a.timeout_hours else None)
    if a.command == 'status':
        jobs = aws('batch', 'describe-jobs', '--jobs', a.exp, *a.rest)['jobs']
        for job in jobs:
            print(job['jobId'], job['jobName'], job['status'], job.get('statusReason', ''))
        return
    o = outputs()
    exp = safe(a.exp)
    base = f"s3://{o['DataBucketName']}/exp/{exp}"
    cpu, gpu = o['CpuQueueArn'], o['GpuQueueArn']
    if a.split and a.split not in SPLITS:
        raise SystemExit('unknown split')
    if a.command == 'inputs':
        for split in a.rest:
            if split not in SPLITS:
                raise SystemExit(f'unknown split {split}')
            submit(f'{exp}-inputs-{split}', cpu, o['OutExpToolsJobDef'], {
                'TOOL': 'make_inputs', 'TRUTH_URI': f'{base}/data/{split}.npz',
                'OUT_URI': f'{base}/inputs/{split}_inputs.npz'}, a.depends)
    elif a.command == 'assemble':
        for split in a.rest:
            submit(f'{exp}-assemble-{split}', cpu, o['OutExpToolsJobDef'], {
                'TOOL': 'assemble', 'SPLIT': split, 'SCENARIOS_URI': a.candidate,
                'OUT_URI': f'{base}/data'}, a.depends, memory_gib=a.memory_gib)
    elif a.command == 'search':
        label = safe(a.label)
        queue, definition = (o['BigCpuQueueArn'], o['OutAutoSimSearchEc2JobDef']) if a.ec2 else (cpu, o['OutAutoSimSearchJobDef'])
        submit(f'{exp}-search-{label}', queue, definition, {
            'AGENT': a.agent, 'TRAIN_SIZE': a.train_size, 'ITERATIONS': a.iterations, 'AGENT_EFFORT': a.effort, 'OBJECTIVE': a.objective,
            'DATA_URI': f'{base}/data/', 'OUT_URI': f'{base}/autosim/{label}/'}, a.depends, memory_gib=a.memory_gib)
    elif a.command == 'program':
        label = safe(a.label)
        candidate = a.candidate or reported_candidate(f'{base}/autosim/{label}/run/')
        submit(f'{exp}-program-{label}-{a.split}', cpu, o['OutAutoSimProgramJobDef'], {
            'CANDIDATE_URI': candidate,
            'DATA_URI': f'{base}/data/', 'INPUTS_URI': f'{base}/inputs/{a.split}_inputs.npz',
            'TRAIN_SIZE': a.train_size, 'RUN_LABEL': label,
            'OUT_URI': f'{base}/pred/autosim/{label}/{a.split}.npz'}, a.depends, memory_gib=a.memory_gib)
    elif a.command == 'nn-train':
        label = safe(a.label)
        env = {'MODEL': a.model, 'TRAIN_SIZE': a.train_size, 'SEED': a.seed or 0,
               'DATA_URI': f'{base}/data/', 'OUT_URI': f'{base}/nn/{label}/'}
        if a.lr:
            env['LR'] = a.lr
        if a.width:
            env['WIDTH'] = a.width
        submit(f'{exp}-nn-{label}', gpu, o['OutNnJobDef'], env, a.depends, memory_gib=a.memory_gib)
    elif a.command == 'nn-predict':
        label = safe(a.label)
        submit(f'{exp}-nnpred-{label}-{a.split}', gpu, o['OutNnJobDef'], {
            'MODE': 'predict', 'CHECKPOINT_URI': f'{base}/nn/{label}/best.pt', 'RUN_LABEL': label,
            'INPUTS_URI': f'{base}/inputs/{a.split}_inputs.npz',
            'OUT_URI': f'{base}/pred/{a.model}/{label}/{a.split}.npz'}, a.depends)
    elif a.command == 'baseline':
        if a.method not in ('analog', 'pod', 'persistence', 'hybrid', 'coarse_lbm'):
            p.error('unknown baseline method')
        if a.train_size is not None and (a.method not in ('analog', 'pod', 'hybrid') or a.train_size < 1):
            p.error('--train-size must be positive and used with analog, pod, or hybrid')
        label = safe(a.label or (a.method if a.train_size is None else f'{a.method}-{a.train_size}'))
        tool = a.method if a.method in ('coarse_lbm', 'hybrid') else 'baseline'
        env = {'TOOL': tool, 'METHOD': a.method, 'RUN_LABEL': label, 'SEED': a.seed or 0,
               'INPUT_URI': f'{base}/inputs/{a.split}_inputs.npz', 'TRAIN_URI': f'{base}/data/train_pool.npz',
               'VAL_URI': f'{base}/data/val.npz', 'OUT_URI': f'{base}/pred/{a.method}/{label}/{a.split}.npz'}
        if a.variant:
            env['VARIANT'] = a.variant
        if a.train_size is not None:
            env.update(TRAIN_SIZE=a.train_size, ORDER_URI=f'{base}/data/condition_order.json')
        submit(f'{exp}-baseline-{label}-{a.split}', cpu, o['OutExpToolsJobDef'], env, a.depends)
    elif a.command == 'score':
        label = safe(a.label)
        submit(f'{exp}-score-{a.method}-{label}-{a.split}', cpu, o['OutExpToolsJobDef'], {
            'TOOL': 'score', 'TRUTH_URI': f'{base}/data/{a.split}.npz',
            'FORCES_URI': f'{base}/data/forces_{a.split}.npz',
            'PRED_URI': f'{base}/pred/{a.method}/{label}/{a.split}.npz',
            'OUT_URI': f'{base}/metrics/{a.train_size}/{a.method}/{label}/{a.split}/metrics.json'}, a.depends)
    elif a.command.startswith('timing-'):
        raw = f'{base}/timings'
        inputs = f'{base}/inputs/val_inputs.npz'
        cpu_env = dict(OMP_NUM_THREADS=8, OPENBLAS_NUM_THREADS=8, MKL_NUM_THREADS=8,
                       TIMING_INSTANCE_TYPE='AWS Fargate ARM64 (8 vCPU)')
        networks = ('unet', 'convnext', 'fno', 'unet_multistep')
        if a.command in ('timing-nn', 'timing-cpu', 'timing-autosim'):
            if a.vcpus not in (None, 8):
                p.error('CPU measurements require 8 vCPUs')
            OPTS['vcpus'] = 8
        if a.command == 'timing-cpu':
            if a.method not in ('persistence', 'analog', 'pod', 'coarse_lbm', 'hybrid'):
                p.error('choose a CPU baseline with --method')
            env = dict(cpu_env, TOOL='timing', METHOD=a.method, SEED=a.seed or 0, INPUT_URI=inputs, OUT_URI=f'{raw}/{a.method}.json')
            if a.train_size is not None:
                if a.method not in ('analog', 'pod', 'hybrid') or a.train_size < 1:
                    p.error('--train-size applies only to a fitted baseline and must be positive')
                env.update(TRAIN_SIZE=a.train_size, ORDER_URI=f'{base}/data/condition_order.json')
            if a.method in ('analog', 'pod', 'hybrid'):
                env['TRAIN_URI'] = f'{base}/data/train_pool.npz'
            if a.method in ('pod', 'hybrid'):
                env['VAL_URI'] = f'{base}/data/val.npz'
            submit(f'{exp}-time-{a.method}', cpu, o['OutExpToolsJobDef'], env, a.depends)
        elif a.command == 'timing-autosim':
            if not a.label or not a.train_size or a.train_size < 1:
                p.error('supply the selected --label and --train-size')
            label = safe(a.label)
            candidate = a.candidate or reported_candidate(f'{base}/autosim/{label}/run/')
            submit(f'{exp}-time-autosim', cpu, o['OutAutoSimProgramJobDef'], dict(cpu_env, MODE='timing',
                   RUN_LABEL=label, CANDIDATE_URI=candidate, DATA_URI=f'{base}/data/', INPUTS_URI=inputs,
                   TRAIN_SIZE=a.train_size, SEED=a.seed or 0, OUT_URI=f'{raw}/autosim.json'), a.depends)
        elif a.command == 'timing-nn':
            if not a.label or a.model not in networks:
                p.error('supply --model and its checkpoint --label')
            label = safe(a.label)
            submit(f'{exp}-time-{a.model}', gpu, o['OutNnJobDef'], dict(MODE='timing', MODEL=a.model, INPUTS_URI=inputs,
                   CHECKPOINT_URI=f'{base}/nn/{label}/best.pt', OUT_URI=f'{raw}/nn-{a.model}.json'), a.depends)
        elif a.command == 'timing-xlb':
            if not a.upstream_h:
                p.error('supply the production gate selection with --upstream-h')
            state = f'exp/{exp}/timing-state/val.npz'
            prep = submit(f'{exp}-time-xlb-state', gpu, o['OutXlbJobDef'], dict(MODE='timing_state',
                          SOURCE_KEY=f'exp/{exp}/inputs/val_inputs.npz', OUT_KEY=state, UPSTREAM_H=a.upstream_h), a.depends)
            submit(f'{exp}-time-xlb', gpu, o['OutXlbJobDef'], dict(MODE='timing', SOURCE_KEY=state,
                   OUT_KEY=f'exp/{exp}/timings/xlb.json'), [prep])
        elif a.command == 'timing-merge':
            if a.model not in networks:
                p.error('supply the validation-selected network with --model')
            submit(f'{exp}-time-merge', cpu, o['OutExpToolsJobDef'], dict(TOOL='timing_merge', NETWORK=a.model,
                   TIMINGS_URI=raw, OUT_URI=f'{base}/timing.json'), a.depends)
        else:
            p.error('unknown timing command')
    elif a.command == 'report':
        submit(f'{exp}-report', cpu, o['OutExpToolsJobDef'], {
            'TOOL': 'report', 'METRICS_URI': f'{base}/metrics', 'OUT_URI': f'{base}/report',
            **({'TIMING_URI': f'{base}/timing.json'} if a.with_timing else {})}, a.depends)
    else:
        raise SystemExit(f'unknown command {a.command}')


if __name__ == '__main__':
    sys.exit(main())
