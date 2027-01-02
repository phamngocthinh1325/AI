"""Second candidate. Add low-noise, short-motion examples to actor 18 fitting.
Run from the repository root using python -m pilot.train_studio_filter BVH OUT.
No writes outside the new OUT. Actor 19 isn't used in this iteration.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from continuity import CAP, DIGEST, GROUPS, RADIUS
from pilot import train_continuity as base
from pilot import train_continuity_candidate as candidate


def low_noise(x,group,i):
    rng=np.random.default_rng(3201+i)
    sigma=CAP[GROUPS.index(group)]
    return [x+rng.normal(size=x.shape)*sigma*s for s in (.008,.02,.04,.075)]


def smoothness(x,group,floor):
    # Penalise sudden changes of acceleration in the reconstructed *clean*
    # trajectory. Existing losses only penalised differences from its jerk.
    z=x/CAP[GROUPS.index(group)]
    u=np.diff(candidate.features(z,floor),n=3,axis=0).reshape(-1,candidate.SIZE)
    v=-np.diff(z,n=3,axis=0).ravel()
    return u.T@u/len(u),u.T@v/len(u)


def train(group,seq,smooth=0.):
    g=GROUPS.index(group)
    clean=[low_noise(x,group,i) for i,x in enumerate(seq)]
    noisy=[base.samples(x,group,18000+100*g+i) for i,x in enumerate(seq)]
    cases=[a+b for a,b in zip(clean,noisy)]
    parts=[base.normal_equations(x,s) for x,s in zip(seq,noisy)]
    old=[base.fit(candidate.omitted(parts,i),RADIUS,1e-6) for i in range(len(seq))]
    ref=np.stack([base.score(x,s,group,k) for x,s,k in zip(seq,cases,old)])
    options=[]
    for floor in (.03,.06,.1):
        normal=[candidate.equations(x,s,group,floor) for x,s in zip(seq,noisy)]
        subtle=[candidate.equations(x,s,group,floor) for x,s in zip(seq,clean)]
        if smooth:
            for row,x in zip(subtle,seq):
                g0,r0=row[0]
                g3,r3=smoothness(x,group,floor)
                row[0]=g0+smooth*g3,r0+smooth*r3
        for balance in (2.,10.,50.):
            stats=[[(a+c*balance,b+d*balance) for (a,b),(c,d) in zip(u,v)]
                   for u,v in zip(normal,subtle)]
            for penalty in (.2,1.,3.):
                def fit(rows):
                    return candidate.fit(rows,floor,1.e-6,penalty)
                trial=[fit(candidate.omitted(stats,i)) for i in range(len(seq))]
                scores=np.stack([candidate.metrics(x,s,group,m) for x,s,m in zip(seq,cases,trial)])
                ratios=scores.mean(0)[:4]/ref.mean(0)[:4]
                spread=[candidate.metrics(x,[x],group,m)[-1] for x,m in zip(seq,trial)]
                minor=np.stack([candidate.metrics(x,s,group,m) for x,s,m in zip(seq,clean,trial)])
                before=np.stack([base.score(x,s,group,k) for x,s,k in zip(seq,clean,old)])
                detail=minor.mean(0)[:4]/before.mean(0)[:4]
                row=dict(group=group,floor=floor,balance=balance,penalty=penalty,
                         held_out_ratio=ratios.tolist(),subtle_ratio=detail.tolist(),clean_spread=spread,
                         passed=bool(max(abs(v-1.) for v in spread)<.02 and max(ratios)<1. and max(detail)<1.))
                score=(not row['passed'],float(max(ratios)+detail.mean()+detail[-1]))
                options.append((score,row,fit(stats)))
    return min(options,key=lambda p:p[0])[1:]


def experiment(data,out,smooth=0.):
    seq=base.clips(data,18)
    result=[train(g,seq[g],smooth) for g in GROUPS]
    out.mkdir(exist_ok=False,parents=True)
    weights=out/"adaptive.npz"
    np.savez_compressed(weights,adaptive=np.stack([p for _,p in result]))
    rows=[r for r,_ in result]
    report=dict(actor=18,clean_jerk_penalty=smooth,protocol="4 whole-take folds, selection only, no independent actor test",
                passed=all(r["passed"] for r in rows),groups=rows,
                baseline=DIGEST,model=candidate.digest(weights.read_bytes()))
    (out/"selection.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    for row in rows:
        print(row["group"],row["passed"],np.round(row["held_out_ratio"],3),np.round(row["subtle_ratio"],3))
    print(report["model"])


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--clean-jerk",type=float,choices=(0.,1.,10.),default=0.)
    args=parser.parse_args()
    experiment(args.data,args.out,args.clean_jerk)
