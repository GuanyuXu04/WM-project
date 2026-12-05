"""Compare evaluation runs with honest error bars, so noise is not mistaken for progress.

Usage:
    python -m assignment.training.planning.compare REF RUN [RUN ...] [--level 0.95]

Each RUN is a run name under planning_eval/, a run directory, or a report.json path. The first run
is the reference; every other run is compared against it on mean max_placed (and placed>=k rates),
or on another per-episode metric with --metric (final_count: boxes still stacked at the end; success):

  * per run: mean +- standard error and a t-distribution confidence interval;
  * vs. reference: difference with a Welch t CI and a permutation-test p-value, plus a paired
    analysis over (scene, sample seed) episodes present in both runs;
  * a verdict: 'better' / 'worse' only if the CI excludes 0 AND p < 1 - level, else 'cannot tell'.
  * resolution: the CI half-width at the current n, and the episodes per run needed to resolve
    a difference of --mde (default 0.2).

Partial runs work too (report.json is rewritten after every finished episode), which allows stopping
a clearly worse run early. Peeking repeatedly inflates false alarms, so use --level 0.99 for that.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def mean_se(x):
    """Mean and its standard error (0 for n < 2)."""
    x = np.asarray(x, float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.


def t_ci(x, level=.95):
    """t-distribution CI of the mean (wider than the bootstrap at small n, as it should be)."""
    m, se = mean_se(x)
    if se == 0:
        return m, m
    h = stats.t.ppf(.5 + level / 2, len(x) - 1) * se
    return m - h, m + h


def welch_diff_ci(a, b, level=.95):
    """Welch t CI of mean(b) - mean(a) for independent samples with unequal variances."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d, se = b.mean() - a.mean(), np.sqrt(va + vb)
    if se == 0:
        return d, d, se
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = stats.t.ppf(.5 + level / 2, df) * se
    return d - h, d + h, se


def permutation_p(a, b, n_perm=10000, rng=None):
    """Two-sided permutation test for a difference in means."""
    rng = rng or np.random.default_rng(2)
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, obs = np.concatenate([a, b]), abs(b.mean() - a.mean())
    idx = np.argsort(rng.random((n_perm, len(pooled))), axis=1)
    perm = pooled[idx]
    d = np.abs(perm[:, len(a):].mean(1) - perm[:, :len(a)].mean(1))
    return float((1 + (d >= obs - 1e-12).sum()) / (1 + n_perm))


def signflip_p(d, n_perm=10000, rng=None):
    """Two-sided sign-flip permutation test that paired differences have mean 0."""
    rng = rng or np.random.default_rng(3)
    d = np.asarray(d, float)
    obs = abs(d.mean())
    flips = rng.choice([-1., 1.], (n_perm, len(d)))
    return float((1 + (np.abs((flips * d).mean(1)) >= obs - 1e-12).sum()) / (1 + n_perm))


def resolve(run):
    p = Path(run)
    for cand in (p, PROJECT_ROOT / 'planning_eval' / run):
        if cand.is_file():
            return cand
        if (cand / 'report.json').is_file():
            return cand / 'report.json'
    raise SystemExit(f'no report.json found for {run!r}')


def load(run):
    """Episodes of a run, each tagged with its sample seed (reconstructed for older reports)."""
    path = resolve(run)
    report = json.loads(path.read_text())
    eps = report['episodes']
    if eps and 'sample_seed' not in eps[0]:
        cfg_path = path.parent / 'run_config.json'
        seeds = json.loads(cfg_path.read_text()).get('seed', [0]) if cfg_path.exists() else [0]
        counts = [s['episodes'] for s in report.get('seed_summaries', [])] or [len(eps)]
        tags = [s for s, c in zip(seeds, counts) for _ in range(c)]
        if len(tags) != len(eps):
            tags = [seeds[0]] * len(eps)
        for e, s in zip(eps, tags):
            e['sample_seed'] = s
    status = report.get('status') or ('interrupted' if report.get('interrupted') else 'complete')
    name = path.parent.name if path.name == 'report.json' else path.stem
    return dict(name=name, status=status, episodes=eps, kind=report.get('kind'), config=report.get('config'))


def verdict(lo, hi, p, level):
    if p < 1 - level and lo > 0:
        return 'BETTER than ref'
    if p < 1 - level and hi < 0:
        return 'WORSE than ref'
    return 'cannot tell apart from ref'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='reference run first, then the runs to compare against it')
    p.add_argument('--level', type=float, default=.95, help='confidence level (use .99 when peeking mid-run)')
    p.add_argument('--target', type=int, default=4)
    p.add_argument('--perm', type=int, default=10000, help='permutations for p-values')
    p.add_argument('--mde', type=float, default=.2, help='difference you care to resolve (episodes needed)')
    p.add_argument('--metric', default='max_placed', choices=['max_placed', 'final_count', 'success'],
                   help='per-episode metric (default max_placed; placed>=k rates only for box counts)')
    args = p.parse_args()

    runs = [load(r) for r in args.runs]
    metric = args.metric
    ks = range(1, args.target + 1) if metric != 'success' else range(0)
    pct = f'{args.level:.0%}'
    print(f'\nmetric: {metric} per episode;  CI = {pct} t-interval;  first run is the reference\n')
    head = (f'{"run":28s} {"status":>11s} {"n":>4s}  {"mean ± SE":>13s}  {pct + " CI":>15s}  '
            + '  '.join(f'{">=" + str(k):>11s}' for k in ks))
    print(head)
    print('-' * len(head))
    for r in runs:
        x = np.array([float(e[metric]) for e in r['episodes']], float)
        m, se = mean_se(x)
        lo, hi = t_ci(x, args.level)
        rates = []
        for k in ks:
            pk, sek = mean_se(x >= k)
            rates.append(f'{pk:.2f}±{sek:.2f}')
        print(f'{r["name"][:28]:28s} {r["status"]:>11s} {len(x):>4d}  {m:6.3f} ± {se:.3f}  '
              f'[{lo:5.2f}, {hi:5.2f}]  ' + '  '.join(f'{s:>11s}' for s in rates))

    ref = runs[0]
    a = np.array([float(e[metric]) for e in ref['episodes']], float)
    ref_by = {(e['scene_seed'], e['sample_seed']): float(e[metric]) for e in ref['episodes']}
    if len(runs) > 1:
        print(f'\nvs reference {ref["name"]!r}:')
    for r in runs[1:]:
        b = np.array([float(e[metric]) for e in r['episodes']], float)
        d = b.mean() - a.mean()
        lo, hi, se_d = welch_diff_ci(a, b, args.level)
        pv = permutation_p(a, b, args.perm)
        print(f'  {r["name"]}:  Δmean {d:+.3f} ± {se_d:.3f}  {pct} CI [{lo:+.2f}, {hi:+.2f}]  p={pv:.3f}  '
              f'->  {verdict(lo, hi, pv, args.level)}')
        pairs = [(ref_by[k], float(e[metric])) for e in r['episodes']
                 if (k := (e['scene_seed'], e['sample_seed'])) in ref_by]
        if len(pairs) >= 5:
            pd = np.array([y - x for x, y in pairs], float)
            plo, phi = t_ci(pd, args.level)
            pp = signflip_p(pd, args.perm)
            print(f'      paired on {len(pd)} shared (scene, seed) episodes:  Δ {pd.mean():+.3f}  '
                  f'{pct} CI [{plo:+.2f}, {phi:+.2f}]  p={pp:.3f}  ->  {verdict(plo, phi, pp, args.level)}')
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        z = stats.norm.ppf(.5 + args.level / 2)
        need = int(np.ceil(2 * (z * sd / args.mde) ** 2))
        print(f'      resolution: CI half-width ±{(hi - lo) / 2:.2f} at this n;  ~{need} episodes per run '
              f'needed to resolve a difference of {args.mde:.2f}')
        if r['status'] != 'complete' or ref['status'] != 'complete':
            print('      note: partial run(s) included')
    if len(runs) > 2:
        print(f'\n  ({len(runs) - 1} comparisons: with many runs, expect ~{(1 - args.level) * (len(runs) - 1):.1f} '
              f'false "better/worse" verdicts by chance; confirm a winner with a fresh run.)')
    print()


if __name__ == '__main__':
    main()
