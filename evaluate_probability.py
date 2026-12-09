"""Offline orientation-conditioned Gaussian Naive Bayes experiment."""
import argparse, csv
from functools import lru_cache
from time import perf_counter_ns
from types import SimpleNamespace
import numpy as np
from gesture.adaptive import AdaptiveClassifier, FEATURES
from gesture.temporal import TemporalClassifier

class ProbabilisticClassifier:
    def __init__(self, x, y, theta):
        self.x, self.y, self.theta = x, y, theta
        self.floor = np.maximum((0.15*x.std(axis=0))**2, 1e-8)
        self.profile = lru_cache(maxsize=91)(self._profile)

    def _profile(self, angle):
        means, variances = [], []
        for c in (1, -1):
            v = self.x[self.y == c]
            w = np.exp(-0.5*((self.theta[self.y == c]-angle)/20)**2)
            w /= w.sum()
            mu = w @ v
            # Shrink local variance toward class-wide variance.
            var = .75*(w @ (v-mu)**2) + .25*v.var(axis=0)
            means.append(mu); variances.append(np.maximum(var,self.floor))
        return np.array(means), np.array(variances)

    def score(self, v, angle):
        mu, var = self.profile(int(np.clip(round(angle),0,90)))
        ll = -.5*np.sum(np.log(var)+(v-mu)**2/var,axis=1)
        return float(np.tanh((ll[0]-ll[1])/2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('training'); p.add_argument('benchmark'); p.add_argument('--margin',type=float,default=0)
    args=p.parse_args()
    base=AdaptiveClassifier(args.training,margin=args.margin)
    model=ProbabilisticClassifier(base.x,base.y,base.theta)
    with open(args.training,encoding='utf-8-sig',newline='') as f:
        train=[r for r in csv.DictReader(f) if r['geometry']=='image3d' and r['valid']=='1' and r['palm_orientation'] and r['gesture'] in ('Open Palm','Four Fingers')]
    groups=np.array([r['rotation']+'|'+r['distance'] for r in train]); correct=0
    for group in np.unique(groups):
        keep=groups!=group; fold=ProbabilisticClassifier(base.x[keep],base.y[keep],base.theta[keep])
        for i in np.flatnonzero(~keep):
            correct += (1 if fold.score(base.x[i],base.theta[i])>0 else -1)==base.y[i]
    print(f'E held-out training: {correct}/{len(groups)} (zero margin)')
    with open(args.benchmark,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    filt=TemporalClassifier(); stats=np.zeros((3,5)); prev={}; phase=None
    def label(s): return 'Unknown' if abs(s)<=args.margin else 'Open Palm' if s>0 else 'Four Fingers'
    for r in rows:
        key=(r['expected'],r['phase'])
        if key!=phase: filt.reset(); prev.clear(); phase=key
        times=[0.,0.,0.]
        if r['hands']!='1' or not r['score']:
            preds=[r['predicted']]*3; filt.reset()
        else:
            a=float(r['orientation']); v=np.array([float(r[f]) for f in FEATURES]); now=float(r['elapsed_ms'])
            start=perf_counter_ns(); raw=base.score(SimpleNamespace(**dict(zip(FEATURES,v)),palm_orientation=a)); times[0]=(perf_counter_ns()-start)/1e6
            start=perf_counter_ns(); score=model.score(v,a); times[1]=(perf_counter_ns()-start)/1e6
            start=perf_counter_ns(); filt.update(now,score,a,float(r['thumb_reference_angle']),float(r['thumb_palm_gap'])); preds=[label(raw),label(score),filt.classify(args.margin)]; times[2]=times[1]+(perf_counter_ns()-start)/1e6
        edge=bool(r['orientation']) and float(r['orientation'])>=65
        for i,pred in enumerate(preds):
            stats[i]+=[pred==r['expected'],edge and pred==r['expected'],edge,i in prev and prev[i]!=pred,times[i]]; prev[i]=pred
    for name,(c,e,n,sw,ms) in zip(('A adaptive','E probability','F probability + temporal'),stats):
        print(f'{name}: {int(c)}/{len(rows)} ({c/len(rows):.2%}), edge {int(e)}/{int(n)} ({e/n:.2%}), switches {int(sw)}, mean offline ms {ms/len(rows):.3f}')
    print('Development benchmark only; temporal resets per phase; probabilities not calibrated.')
if __name__=='__main__': main()
