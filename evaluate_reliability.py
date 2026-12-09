"""Offline comparison; no live application changes. Requires numpy and existing gesture modules."""
import argparse, csv, math
from collections import defaultdict
from time import perf_counter_ns
from types import SimpleNamespace
import numpy as np
from gesture.adaptive import AdaptiveClassifier, FEATURES, fit
from gesture.temporal import TemporalClassifier


def profile(x,y,theta,angle):
    idx=np.concatenate([a[np.argsort(abs(theta[a]-angle),kind='stable')[:10]] for a in (np.flatnonzero(y==1),np.flatnonzero(y==-1))])
    return fit(x[idx],y[idx])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('training'); p.add_argument('benchmark'); p.add_argument('--margin',type=float,default=0)
    args=p.parse_args()
    model=AdaptiveClassifier(args.training,margin=args.margin)
    with open(args.training,encoding='utf-8-sig',newline='') as f:
        train=[r for r in csv.DictReader(f) if r['geometry']=='image3d' and r['valid']=='1' and r['palm_orientation'] and r['gesture'] in ('Open Palm','Four Fingers')]
    x,y,theta=model.x,model.y,model.theta
    groups=np.array([r['rotation']+'|'+r['distance'] for r in train])
    correct=np.zeros_like(x)
    for group in np.unique(groups):
        test=groups==group; keep=~test
        if min(sum(y[keep]==1),sum(y[keep]==-1))<10: raise ValueError('Insufficient training samples in fold')
        for i in np.flatnonzero(test):
            t,s,sd,w=profile(x[keep],y[keep],theta[keep],theta[i])
            correct[i]=np.where(s*(x[i]-t)>=0,1,-1)==y[i]
    def weights(angle):
        # Smooth local balanced accuracy, fixed bandwidth, no benchmark labels.
        kernel=np.exp(-0.5*((theta-angle)/20)**2)
        acc=np.mean([np.average(correct[y==c],axis=0,weights=kernel[y==c]) for c in (1,-1)],axis=0)
        r=np.maximum(0,2*acc-1)
        return r/r.sum() if r.sum()>0 else np.ones(len(FEATURES))/len(FEATURES)
    print('Held-out training feature weights:')
    for a in (0,45,75,90): print(a,dict(zip(FEATURES,np.round(weights(a),3))))
    with open(args.benchmark,encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    filters=[TemporalClassifier(),TemporalClassifier()]; stats=defaultdict(lambda:[0,0,0,0,0.]); prev={}; phase=None
    def label(s): return 'Unknown' if abs(s)<=args.margin else 'Open Palm' if s>0 else 'Four Fingers'
    mismatch=0
    for row in rows:
        key=(row['expected'],row['phase'])
        if key!=phase:
            for filt in filters: filt.reset()
            prev.clear(); phase=key
        times=[0.]*4
        if row['hands']!='1' or not row['score']:
            preds=[row['predicted']]*4
            for filt in filters: filt.reset()
        else:
            a=float(row['orientation']); v=np.array([float(row[f]) for f in FEATURES]); now=float(row['elapsed_ms'])
            start=perf_counter_ns(); raw=model.score(SimpleNamespace(**dict(zip(FEATURES,v)),palm_orientation=a)); times[0]=(perf_counter_ns()-start)/1e6
            mismatch+=abs(raw-float(row['score']))>1e-8
            start=perf_counter_ns(); t,s,sd,w=profile(x,y,theta,a); new=float(weights(a)@np.tanh(s*(v-t)/sd)); times[2]=(perf_counter_ns()-start)/1e6
            preds=[label(raw),None,label(new),None]
            for j,score in enumerate((raw,new)):
                start=perf_counter_ns(); filt=filters[j]; filt.update(now,score,a,float(row['thumb_reference_angle']),float(row['thumb_palm_gap'])); preds[2*j+1]=filt.classify(args.margin); times[2*j+1]=times[2*j]+(perf_counter_ns()-start)/1e6
        edge=bool(row['orientation']) and float(row['orientation'])>=65
        for i,pred in enumerate(preds):
            z=stats[i]; z[0]+=pred==row['expected']; z[1]+=edge and pred==row['expected']; z[2]+=edge; z[3]+=i in prev and prev[i]!=pred; z[4]+=times[i]; prev[i]=pred
    print('Raw score mismatches:',mismatch,'of',len(rows))
    for i,name in enumerate(('A adaptive','B adaptive + temporal','C reliability','D reliability + temporal')):
        c,e,n,sw,ms=stats[i]; print(f'{name}: {c}/{len(rows)} ({c/len(rows):.2%}), edge {e}/{n} ({e/n:.2%}), switches {sw}, mean offline ms {ms/len(rows):.3f}')
    print('Temporal replay resets at phase boundaries; preparation frames are unavailable. C/D timings include uncached profile fitting; not live latency.')

if __name__=='__main__': main()
