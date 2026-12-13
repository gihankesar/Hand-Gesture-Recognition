"""Exploratory statistics for orientation-guided geometry benchmarks."""
import argparse
import csv
from pathlib import Path
import numpy as np


def regression(x, y, degree):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) <= degree or len(np.unique(x)) <= degree:
        return None
    design = np.vander(x, degree + 1, increasing=True)
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum((y - design @ coef) ** 2) / total if total > 0 else np.nan
    return coef, r2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path('geometry_analysis'))
    parser.add_argument('--target-only', action='store_true')
    args = parser.parse_args()
    with args.csv.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'condition','mode','valid','target_ok','relative_tilt_deg','baseline_rms','local_rms'}
        if not required.issubset(reader.fieldnames or []):
            parser.error('Expected guided benchmark columns: ' + ', '.join(sorted(required)))
        rows = list(reader)
    if not rows:
        parser.error('Empty benchmark')
    args.output.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    conditions = list(dict.fromkeys(r['condition'] for r in rows))
    modes = sorted(set(r['mode'] for r in rows))
    summary = []
    selected = []
    for condition in conditions:
        for mode in modes:
            group = [r for r in rows if r['condition']==condition and r['mode']==mode]
            if not group:
                continue
            valid = [r for r in group if r['valid']=='1']
            usable = []
            for r in valid:
                if args.target_only and r['target_ok']!='1':
                    continue
                try:
                    values = [float(r[k]) for k in ('relative_tilt_deg','baseline_rms','local_rms')]
                except (ValueError, TypeError):
                    continue
                if np.all(np.isfinite(values)):
                    usable.append(values)
                    selected.append((mode, condition, *values))
            s = dict(condition=condition, mode=mode, total=len(group), valid=len(valid), used=len(usable), invalid_pct=100*(1-len(valid)/len(group)), target_pct=100*sum(r['target_ok']=='1' and r['valid']=='1' for r in group)/len(group))
            for i, name in [(1,'baseline'),(2,'local')]:
                a = np.array([v[i] for v in usable])
                for stat, fn in [('mean',np.mean),('median',np.median),('sd',np.std)]:
                    s[name+'_'+stat] = float(fn(a)) if len(a) else np.nan
            b = s['baseline_mean']
            s['improvement_pct'] = 100*(1-s['local_mean']/b) if b>0 else np.nan
            summary.append(s)
            print(f'{condition} | {mode}: {len(usable)}/{len(group)} used, improvement {s["improvement_pct"]:.2f}%, target {s["target_pct"]:.1f}%')
    with (args.output/'summary.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    for mode in modes:
        group = [s for s in summary if s['mode']==mode]
        pos = np.arange(len(group))
        fig, ax = plt.subplots(figsize=(10,5))
        ax.bar(pos-.2,[s['baseline_mean'] for s in group],.4,label='Baseline')
        ax.bar(pos+.2,[s['local_mean'] for s in group],.4,label='Local')
        ax.set_xticks(pos,[s['condition'] for s in group],rotation=25,ha='right')
        ax.set_ylabel('Mean RMS (palm-width units)'); ax.set_title(mode); ax.legend()
        fig.tight_layout(); fig.savefig(args.output/f'{mode}_comparison.png',dpi=160); plt.close(fig)
    fits = []
    # Restrict tilt regression to stationary and sideways conditions to avoid mixing roll/translation.
    for mode in modes:
        data = np.array([[x,b,l] for m,c,x,b,l in selected if m==mode and ('stationary' in c.lower() or 'sideways' in c.lower())])
        if len(data)<3:
            continue
        x = data[:,0]
        fig, ax = plt.subplots(figsize=(8,5))
        for i,name in [(1,'baseline'),(2,'local')]:
            y = data[:,i]
            r = np.corrcoef(x,y)[0,1] if np.std(x)>0 and np.std(y)>0 else np.nan
            scatter = ax.scatter(x,y,s=8,alpha=.2,label=name)
            grid = np.linspace(x.min(),x.max(),200)
            for degree in (1,2):
                result = regression(x,y,degree)
                if result is None:
                    continue
                coef,r2 = result
                fits.append(dict(mode=mode,representation=name,degree=degree,n=len(x),pearson_r=r,r2=r2,intercept=coef[0],linear=coef[1],quadratic=coef[2] if degree==2 else ''))
                ax.plot(grid,np.polynomial.polynomial.polyval(grid,coef),color=scatter.get_facecolor()[0],alpha=1,linestyle='-' if degree==1 else '--',label=f'{name} degree {degree}, R²={r2:.3f}')
                print(f'{mode} {name} degree {degree}: r={r:.3f}, R²={r2:.3f}, coefficients={coef}')
        ax.set(xlabel='Relative palm tilt (degrees)',ylabel='RMS (palm-width units)',title=f'{mode}: exploratory tilt regression'); ax.legend(); fig.tight_layout(); fig.savefig(args.output/f'{mode}_regression.png',dpi=160); plt.close(fig)
    if fits:
        with (args.output/'regression.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(fits[0])); writer.writeheader(); writer.writerows(fits)
    print('Exploratory in-sample fits only; consecutive frames are dependent. No causal or generalization claims.')
    print('Saved:',args.output.resolve())


if __name__=='__main__':
    main()
