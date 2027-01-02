"""Fit a small residual AFTER the stable filter, with cross-fitting by take.

Fitting uses actor 18 only. Do not load these weights in a running service.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np

from continuity import GROUPS, RADIUS, DIGEST, correct
from pilot import train_continuity as base
from pilot import train_continuity_candidate as nonlinear
from pilot.train_studio_filter import low_noise


def measure(rows,group,ws):
    errors=[]
    for (gold,seen),w in zip(rows,ws):
        recovered=np.stack([correct(x,group,w) if w is not None else x for x in seen])
        delta=recovered-gold
        errors.append([np.mean(abs(np.diff(delta,n=k,axis=1))) for k in range(4)])
    return np.mean(errors,axis=0)


def retime(x,seed):
    """Perturb the capture clock, staying within adjacent samples in order."""
    rng=np.random.default_rng(seed)
    t=np.arange(len(x))
    out=[]
    for scale in (.08,.18,.30,.45):
        positions=t+scale*rng.uniform(-1,1,len(t))
        positions[[0,-1]]=t[[0,-1]]
        out.append(np.column_stack([np.interp(positions,t,a) for a in x.T]))
    return out


def learn(seq,group,convex=False,timing=False,passive=False):
    g=GROUPS.index(group)
    samples=[base.samples(x,group,18000+100*g+i) for i,x in enumerate(seq)]
    stats=[base.normal_equations(x,v) for x,v in zip(seq,samples)]

    def corrected(keep):
        # No test take participates in estimation of either layer.
        stable=base.fit([stats[i] for i in keep],RADIUS,1e-6)
        # Original experiment fits amplitude corruption. Timing mode
        # instead learns fractional-clock correction against a stable pose.
        if timing:
            cleaned=[correct(x,group,stable) for x in seq]
            return [(y,[y,*retime(y,8100+100*g+i)]) for i,y in enumerate(cleaned)]
        return [(x,[correct(z,group,stable) for z in s+low_noise(x,group,i)])
                for i,(x,s) in enumerate(zip(seq,samples))]

    def solve(rows,reg):
        parts=[base.normal_equations(x,seen) for x,seen in rows]
        if passive:
            # Constrain gain at 0..15 Hz instead of constraining the sign of
            # every coefficient. Allow gentle deceleration around extrema.
            from scipy.optimize import minimize, LinearConstraint
            gram=sum(a for a,_ in parts)+len(parts)*reg*np.eye(RADIUS)
            rhs=sum(b for _,b in parts)
            scale=np.trace(gram)
            omega=np.linspace(0,np.pi,65)[1:,None]
            band=1.-np.cos(omega*np.arange(1,RADIUS+1))
            rule=LinearConstraint(band,.18*(1.-np.cos(omega[:,0])),1.)
            result=minimize(lambda k:(.5*k@gram@k-rhs@k)/scale,np.r_[.3,np.zeros(RADIUS-1)],
                jac=lambda k:(gram@k-rhs)/scale,constraints=rule,method="SLSQP",
                options=dict(ftol=1.e-12,maxiter=200))
            if not result.success:
                raise ValueError(result.message)
            return result.x
        if not convex:
            return base.fit(parts,RADIUS,reg)
        # Convex combination of symmetric pairs and the current sample.
        # A non-negative response avoids ringing around fast settling poses.
        from scipy.optimize import nnls
        gram=sum(a for a,_ in parts)+len(parts)*reg*np.eye(RADIUS)
        rhs=sum(b for _,b in parts)
        root=np.linalg.cholesky(gram)
        w,_=nnls(root.T,np.linalg.solve(root,rhs))
        return w/max(1.,w.sum()/.8)

    splits=[]
    for i in range(len(seq)):
        keep=[k for k in range(len(seq)) if i!=k]
        rows=corrected(keep)
        splits.append(([rows[k] for k in keep],rows[i]))
    held=[v for _,v in splits]
    ref=measure(held,group,[None]*len(held))
    grid=[]
    for reg in (1e-7,1e-6,1e-5,1e-4):
        ws=[solve(rows,reg) for rows,_ in splits]
        ratios=measure(held,group,ws)/ref
        spread=[]
        for (x,seen),w in zip(held,ws):
            y=correct(seen[0],group,w)
            spread.append(np.linalg.norm(y-y.mean(0))/np.linalg.norm(x-x.mean(0)))
        ok=bool(np.max(ratios)<1. and np.max(abs(np.array(spread)-1.))<.02)
        info=dict(group=group,reg=reg,ratios=ratios.tolist(),clean_range=spread,passed=ok)
        grid.append(((not ok,ratios.mean()+max(ratios)),info))
    _,best=min(grid,key=lambda row:row[0])
    return best,solve(corrected(range(len(seq))),best["reg"])


def experiment(data,out,convex=False,timing=False,passive=False):
    seq=base.clips(data,18)
    result=[learn(seq[g],g,convex,timing,passive) for g in GROUPS]
    out.mkdir(exist_ok=False,parents=True)
    checkpoint=out/"residual.npz"
    np.savez_compressed(checkpoint,kernel=np.stack([w for _,w in result]))
    groups=[r for r,_ in result]
    report=dict(actor=18,passive=passive,timing=timing,convex=convex,protocol="whole-take cross-validation for selection",baseline=DIGEST,
                model=nonlinear.digest(checkpoint.read_bytes()),passed=all(r["passed"] for r in groups),
                metrics=["position_mae","velocity_mae","acceleration_mae","jerk_mae"],groups=groups)
    (out/"selection.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    for r,w in result:
        print(r["group"],r["passed"],np.round(r["ratios"],3),np.round(w,3))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--convex",action="store_true")
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--passive",action="store_true")
    args=parser.parse_args()
    experiment(args.data,args.out,args.convex,args.timing,args.passive)
