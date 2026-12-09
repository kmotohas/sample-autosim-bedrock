"""Condition-block inference. Inputs to pairwise tests are ID-keyed mappings."""
import numpy as np
from scipy.stats import friedmanchisquare, rankdata, studentized_range


def repetitions(reports, metric='main'):
    runs = [{row['condition_id']: row[metric] for row in report['per_condition']} for report in reports]
    matrix = aligned(*runs)
    return dict(runs=runs, means=matrix.mean(axis=1).tolist(), median_by_condition=dict(zip(sorted(runs[0]), np.median(matrix, axis=0).tolist())))


def aligned(*records):
    if not records or not records[0] or any(row.keys() != records[0].keys() for row in records):
        raise ValueError('Expected identical, nonempty condition ID sets')
    values = np.array([[row[key] for key in sorted(row)] for row in records], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Use ranked scores including failures')
    return values


def bootstrap(left, right, *, ratio=False, seed=0, draws=10000, ood=None, margin=0.):
    """Pair within strata. Ratio is ratio of means; H3 is OOD difference minus ID difference."""
    rng = np.random.default_rng(seed)
    def sample(pair):
        first, second = aligned(*pair)
        indices = rng.integers(len(first), size=(draws, len(first)))
        if ratio:
            denominators = second[indices].mean(axis=1)
            if np.any(denominators <= 0) or np.mean(second) <= 0:
                raise ValueError('Non-inferiority ratio undefined: zero denominator')
            return first.mean() / second.mean(), first[indices].mean(axis=1) / denominators
        delta = first - second
        return delta.mean(), delta[indices].mean(axis=1)
    estimate, resamples = sample((left, right))
    if ood is not None:
        other, other_samples = sample(ood)
        estimate, resamples = other - estimate, other_samples - resamples
    ci = np.quantile(resamples, [.025, .975])
    return dict(estimate=float(estimate), ci=ci.tolist(), upper_below_margin=bool(ci[1] < margin),
                p_one_sided=float((1 + np.count_nonzero(resamples - estimate <= estimate - margin)) / (draws + 1)))


def h1(autosim, networks, **options):
    if len(networks) != 4:
        raise ValueError('H1 requires all four prespecified NNs')
    comparisons = {name: bootstrap(autosim, scores, **options) for name, scores in networks.items()}
    return dict(comparisons=comparisons, passed_ci=all(row['upper_below_margin'] for row in comparisons.values()), p_one_sided=max(row['p_one_sided'] for row in comparisons.values()))


def h2(nn_short, autosim_short, **options):
    return bootstrap(nn_short, autosim_short, ratio=True, margin=1.10, **options)


def h3(autosim_id, nn_id, autosim_ood, nn_ood, **options):
    return bootstrap(autosim_id, nn_id, ood=(autosim_ood, nn_ood), **options)


def holm(pvalues):
    """Adjusted family-wise p-values, returned in original order."""
    values = np.asarray(pvalues, dtype=float)
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError('Invalid p-value')
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted.tolist()


def rankings(methods, alpha=.05):
    matrix = aligned(*methods.values())
    count, blocks = matrix.shape
    ranks = rankdata(matrix, axis=0).mean(axis=1)
    statistic, pvalue = (0., 1.) if (matrix == matrix[0]).all() else friedmanchisquare(*matrix)
    cd = studentized_range.ppf(1-alpha, count, np.inf) * np.sqrt(count * (count+1) / (12 * blocks))
    return dict(mean_ranks=dict(zip(methods, ranks.tolist())), friedman=float(statistic), pvalue=float(pvalue), nemenyi_cd=float(cd))
