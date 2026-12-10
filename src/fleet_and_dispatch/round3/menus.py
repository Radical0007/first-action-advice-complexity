"""Deterministic and random public-state menus with a common LLF anchor."""
from itertools import combinations

import numpy as np

from common.control import baseline, fix_total, ordered_fill, waterfill
from common.io import require
from fleet_and_dispatch.exp5b_anchored_controller.anchored import (
    A4C, RANDOM, PHYSICAL_TOL, distinct_rows, farthest, first_bounds, project_batch, random_actions, structured,
)


ENERGY="LLF-Energy"
TIME="LLF-Time"
PORTFOLIO="Priority-Portfolio-Menu"
CONVEX="Convex-Interpolation-Menu"
MENU_METHODS=(A4C,PORTFOLIO,CONVEX,RANDOM)
CORE=(ENERGY,TIME,"EDF","LDF","Prop-Urgency")
BASE=(*CORE,"Prop-Rate")
PORTFOLIO_MODES=(*BASE,"Uniform-Fraction","Mid-Slack-EDF","Mid-Slack-LDF",
                 "Waterfill-Remaining-Energy","Waterfill-Remaining-Slack")
CONVEX_MODES=(ENERGY,"EDF","LDF","Prop-Urgency","Prop-Rate")


def dispatch(method,caps,ends,demand,p,bounds):
    lo,hi=bounds
    if method in BASE and method!=TIME:
        return baseline("LLF" if method==ENERGY else method,caps,ends,demand,p,bounds)
    if method=="Uniform-Fraction":
        width=hi-lo
        z=np.clip((p-lo.sum())/max(width.sum(),1e-15),0.,1.)
        return fix_total(lo+z*width,p,lo,hi)
    if method=="Waterfill-Remaining-Energy":
        return waterfill(lo,hi,np.maximum(0.,demand-lo),p)
    if method=="Waterfill-Remaining-Slack":
        return waterfill(lo,hi,np.maximum(0.,(ends+1)*caps-demand),p)
    laxity=(ends+1)-demand/caps
    if method==TIME:
        order=np.argsort(laxity,kind="stable")
    else:
        require(method in ("Mid-Slack-EDF","Mid-Slack-LDF"),("unknown heuristic",method))
        q1,q3=np.quantile(laxity,[.25,.75])
        middle=(laxity>=q1)&(laxity<=q3)
        deadline=ends if method.endswith("EDF") else -ends
        # Stable index is the fixed public vehicle ID within this state's vector.
        order=np.lexsort((np.arange(len(ends)),deadline,~middle))
    return fix_total(lo+ordered_fill(hi-lo,p-lo.sum(),order),p,lo,hi)


def build(method,caps,ends,demand,p,bits,anchor=ENERGY,rng=None,bounds=None):
    lo,hi=first_bounds(caps,ends,demand,bounds)
    require(lo.sum()-PHYSICAL_TOL<=p<=hi.sum()+PHYSICAL_TOL,"public target outside current physical interval")
    core=dispatch(anchor,caps,ends,demand,p,(lo,hi))
    if min(p-lo.sum(),hi.sum()-p)<=1e-12:
        return core[None]
    if method==A4C:
        # Use the exact round-2 structured pool and its rate-normalized sampler.
        pool=structured(caps,ends,demand,p,A4C,(lo,hi))
    elif method==RANDOM:
        require(rng is not None,"random menu must use a reproducible stream")
        points=random_actions(lo,hi,p,3*2**bits,rng)
        return distinct_rows(np.vstack((core,points)))[:2**bits]
    else:
        require(method in (PORTFOLIO,CONVEX),("unknown menu",method))
        picked=PORTFOLIO_MODES if method==PORTFOLIO else CONVEX_MODES
        base={m:dispatch(m,caps,ends,demand,p,(lo,hi)) for m in picked}
        points=list(base.values())
        if method==PORTFOLIO:
            points.extend(.5*(base[a]+base[b]) for a,b in combinations(CORE,2))
        else:
            points.append(np.mean(points,axis=0))
            points.extend((1-w)*base[a]+w*base[b] for a,b in combinations(CONVEX_MODES,2)
                          for w in (.25,.5,.75))
        pool=project_batch(np.stack(points),p,lo,hi)
    # Identical de-duplication grid, coordinate normalization, and seeded FPS for deterministic methods.
    points=distinct_rows(np.vstack((core,pool)))
    return farthest(points,points[:1],2**bits,caps)
