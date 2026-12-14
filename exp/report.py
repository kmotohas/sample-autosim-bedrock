"""Report condition-paired experiments from SIZE/METHOD/RUN/SPLIT/metrics.json."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from eval.stats import aligned, h1, h2, h3, holm, rankings, repetitions

NETWORKS = ('unet', 'convnext', 'fno', 'unet_multistep')
OOD = ('test_ood_slant', 'test_ood_speed')


def gather(root):
    groups = defaultdict(dict)
    for path in sorted(root.rglob('metrics.json')):
        size, method, run, split = path.relative_to(root).parts[-5:-1]
        data = json.loads(path.read_text())
        # coarse_lbm predictions live under the method directory 'coarse_lbm' with the variant in the metadata
        # ('coarse_lbm_eq', 'coarse_lbm_neq'); the metadata name is the method key.
        named = data['meta']['method']
        if not (named == method or named.startswith(method + '_')) or data['meta']['run_label'] != run:
            raise ValueError(f'metadata/path mismatch: {path}')
        method = named
        if method == 'autosim':
            # E1/E2 (main LLM, main objective) stay 'autosim'; E6 and E7 runs share the size and method
            # directory, so their labels separate them into their own groups.
            for prefix, name in (('e6-', 'autosim_e6'), ('e7-claude-opus-', 'autosim_opus'), ('e7-codex-astra-', 'autosim_astra')):
                if run.startswith(prefix):
                    method = name
        runs = groups[int(size), split, method]
        if run in runs:
            raise ValueError(f'duplicate run: {path}')
        runs[run] = data
    if not groups:
        raise ValueError('no metrics.json files')
    return groups


def hypotheses(groups, timing=None):
    def scores(size, split, method, metric='main'):
        runs = groups.get((size, split, method), {})
        if len(runs) != 3:
            raise KeyError(f'{size}/{method}/{split} needs three repeats')
        return repetitions(runs.values(), metric)['median_by_condition']
    def winner():
        return min(NETWORKS, key=lambda method: np.mean(list(scores(384, 'val', method).values())))
    def generalization():
        method = winner()
        rows = {split: h3(scores(384, 'test_id', 'autosim'), scores(384, 'test_id', method),
                          scores(384, split, 'autosim'), scores(384, split, method)) for split in OOD}
        return dict(network=method, comparisons=rows, passed_ci=all(row['upper_below_margin'] for row in rows.values()),
                    p_one_sided=max(row['p_one_sided'] for row in rows.values()))
    checks = dict(H1=lambda: h1(scores(38, 'test_id', 'autosim'), {net: scores(38, 'test_id', net) for net in NETWORKS}),
                  H2=lambda: dict(network=winner(), **h2(scores(384, 'test_id', winner(), 'short'), scores(384, 'test_id', 'autosim', 'short'))),
                  H3=generalization)
    results = {}
    for name, check in checks.items():
        try:
            results[name] = check()
        except (KeyError, ValueError) as exc:
            results[name] = dict(unavailable=str(exc))
    results['H4'] = dict(unavailable='no matched protocol-compliant CPU/GPU timing benchmark')
    if timing is None:
        try:
            method = winner()
            evidence = {}
            for name, device in [('autosim', 'cpu'), (method, 'cuda')]:
                records = groups[384, 'test_id', name]
                if len(records) != 3:
                    raise KeyError('incomplete timing replicates')
                seconds, hardware = [], set()
                for run in records.values():
                    meta = run['meta']
                    clock = meta['timing']
                    if (meta['device'].split(':')[0] != device or meta['threads'] != 8 or not meta['hardware']
                            or (clock['repetitions'], clock['batch_size'], clock['steps']) != (20, 1, 64)):
                        raise KeyError('incompatible timing evidence')
                    hardware.add(meta['hardware'])
                    seconds.append(clock['median_s'])
                if len(hardware) != 1:
                    raise KeyError('hardware varies across repeats')
                evidence[device] = dict(hardware=hardware.pop(), median_s=float(np.median(seconds)))
            timing = dict(batch_size=1, steps=64, repetitions=20, cpu_threads=8, gpu_count=1, network=method,
                          hardware=evidence, nn_gpu_median_s=evidence['cuda']['median_s'],
                          autosim_cpu_median_s=evidence['cpu']['median_s'])
        except KeyError:
            pass
    if timing is not None:
        if 'records' in timing:
            try:
                selected = winner()
            except KeyError:
                selected = None
            if selected is not None and selected != timing['network']:
                raise ValueError(f'E5 network differs from validation winner: expected {selected}')
        if not (timing['batch_size'] == 1 and timing['steps'] == 64 and timing['repetitions'] == 20
                and timing['cpu_threads'] == 8 and timing['gpu_count'] == 1 and timing['nn_gpu_median_s'] > 0
                and timing['autosim_cpu_median_s'] > 0 and timing['hardware']):
            raise ValueError('H4 requires the §5.4 timing protocol')
        ratio = timing['nn_gpu_median_s']/timing['autosim_cpu_median_s']
        results['H4'] = dict(benchmark=timing, nn_gpu_over_autosim_cpu=ratio, passes_timing_threshold=ratio <= .1)
        if 'condition_timings' in timing:
            times = timing['condition_timings']
            gpu, cpu = aligned(times['nn_gpu'], times['autosim_cpu'])
            if len(cpu) < 2 or min(cpu.min(), gpu.min()) <= 0:
                raise ValueError('H4 needs paired positive timing medians from independent conditions')
            observed = np.median(gpu)/np.median(cpu)
            if not (np.isclose(np.median(gpu), timing['nn_gpu_median_s']) and
                    np.isclose(np.median(cpu), timing['autosim_cpu_median_s'])):
                raise ValueError('timing medians disagree with condition benchmarks')
            sample = np.random.default_rng(0).integers(len(cpu), size=(10000, len(cpu)))
            ratios = np.median(gpu[sample], axis=1)/np.median(cpu[sample], axis=1)
            results['H4'].update(ci=np.quantile(ratios, [.025, .975]).tolist(),
                                 p_one_sided=(1+np.count_nonzero(ratios-observed <= observed-.1))/10001)
        elif 'p_one_sided' in timing:
            if not timing.get('pvalue_source'):
                raise ValueError('H4 p-value requires provenance')
            results['H4']['p_one_sided'] = timing['p_one_sided']
    if all('p_one_sided' in row for row in results.values()):
        for row, corrected in zip(results.values(), holm([row['p_one_sided'] for row in results.values()])):
            row['holm_p'] = corrected
            row['accepted'] = corrected < .05 and row.get('passed_ci', row.get('upper_below_margin', row.get('passes_timing_threshold')))
    return results


def report(root, out, timing=None):
    groups = gather(root)
    out.mkdir(exist_ok=True, parents=True)
    summaries, blocks = [], defaultdict(dict)
    for (size, split, method), runs in sorted(groups.items()):
        stats = repetitions(runs.values())
        blocks[size, split][method] = stats['median_by_condition']
        row = dict(size=size, split=split, method=method, run_means=dict(zip(runs, stats['means'])),
                   main=float(np.mean(list(stats['median_by_condition'].values()))))
        for key in ('vrmse_t', 'duration', 'k_log10', 'temporal_change_log10'):
            values = np.asarray([[cond['unclipped'][key] for cond in sorted(run['per_condition'], key=lambda cond: cond['condition_id'])]
                                 for run in runs.values()], dtype=float)
            average = np.mean(np.median(values, axis=0), axis=0)
            row[key] = average.tolist() if np.isfinite(average).all() else None
        seconds = [run['meta'].get('timing', {}).get('median_s') for run in runs.values()]
        row['median_s'] = float(np.median(seconds)) if all(value is not None for value in seconds) else None
        if method.startswith('coarse_lbm') and row['vrmse_t'] is not None:
            row['restart_vrmse_first_four'] = row['vrmse_t'][:4]
        summaries.append(row)
    ranks = {f'{size}/{split}': rankings(methods) for (size, split), methods in blocks.items() if len(methods) >= 3}
    result = dict(groups=summaries, hypotheses=hypotheses(groups, timing), descriptive_ranks=ranks)
    (out/'report.json').write_text(json.dumps(result, allow_nan=False, indent=2))
    lines = ['# Wake forecast experiments', 'Condition means across starts; medians across runs. Lower main vRMSE is better.',
             '', '|Size|Split|Method|Main vRMSE|Run means|', '|---:|---|---|---:|---|']
    for row in summaries:
        lines.append(f"|{row['size']}|{row['split']}|{row['method']}|{row['main']:.4g}|{row['run_means']}|")
    lines.extend(['', '## Hypotheses'])
    for key, row in result['hypotheses'].items():
        lines.append(f"- {key}: {row.get('unavailable') or ('accepted' if row.get('accepted') else 'not accepted' if 'accepted' in row else 'Holm family incomplete')}")
    if timing and timing.get('records'):
        lines.extend(['', '## E5: batch-one 64-step rollout (seconds)',
                      '|Method|Device|Instance / processor|Warm median|Warm p95|First call|Setup|Input transfer|Output transfer|',
                      '|---|---|---|---:|---:|---:|---:|---:|---:|'])
        for clock in timing['records']:
            machine = clock['hardware']
            processor = machine['gpu_model'] or machine['cpu_model']
            values = '|'.join(f'{clock[key]:.6g}' for key in ('median_s', 'p95_s', 'first_call_s', 'setup_s',
                                                              'input_transfer_s', 'output_transfer_s'))
            lines.append(f"|{clock['method']}|{clock['device']}|{machine['instance_type']} / {processor}|{values}|")
    for row in summaries:
        if 'restart_vrmse_first_four' in row:
            lines.append(f"- {row['method']} ({row['size']}, {row['split']}): first four saved-step vRMSE vs reference: {row['restart_vrmse_first_four']}")
    for key in ('vrmse_t', 'duration', 'k_log10', 'temporal_change_log10', 'data_size', 'ood_degradation', 'accuracy_vs_time'):
        fig, axis = plt.subplots(figsize=(8, 4), layout='constrained')
        for method in sorted({row['method'] for row in summaries}):
            rows = [row for row in summaries if row['method'] == method and row['split'] == 'test_id']
            if key == 'data_size':
                axis.plot([row['size'] for row in rows], [row['main'] for row in rows], 'o-', label=method)
            for row in rows:
                label = f"{method} ({row['size']})"
                if key == 'vrmse_t' and row[key] is not None:
                    axis.plot(np.arange(1, 65), row[key], label=label)
                elif key in ('duration', 'k_log10', 'temporal_change_log10') and row[key] is not None:
                    axis.bar(label, row[key])
                elif key == 'accuracy_vs_time' and row['median_s'] is not None:
                    axis.scatter(row['median_s'], row['main'], label=label)
                elif key == 'ood_degradation':
                    for other in summaries:
                        if other['method'] == method and other['size'] == row['size'] and other['split'] in OOD:
                            axis.bar(label+' '+other['split'], other['main']-row['main'])
        axis.set_title(key.replace('_', ' '))
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize='x-small')
        if key == 'accuracy_vs_time':
            axis.set(xlabel='Median rollout time (seconds)', ylabel='Main vRMSE')
        elif key == 'data_size':
            axis.set(xlabel='Training trajectories', ylabel='Main vRMSE')
        elif key == 'vrmse_t':
            axis.set(xlabel='Forecast step', ylabel='Unclipped vRMSE')
        else:
            axis.tick_params(axis='x', labelrotation=70)
        if not axis.has_data():
            axis.text(.5, .5, 'No comparable measurements', ha='center')
        fig.savefig(out/(key+'.png')); plt.close(fig)
        lines.append(f'\n![{key}]({key}.png)')
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'out'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--timing', type=Path)
    args = parser.parse_args()
    report(args.root, args.out, json.loads(args.timing.read_text()) if args.timing else None)
