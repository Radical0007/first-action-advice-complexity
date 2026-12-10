"""Shared rollout and single-action evaluation using unmodified round-2 encoders."""
from time import perf_counter

import numpy as np

from common.control import action_error, cross_values, values
from common.io import require
from common.transport import Transport
from fleet_and_dispatch.exp5b_anchored_controller.anchored import PHYSICAL_TOL,TIE_TOL,select_anchored_code
from fleet_and_dispatch.exp5b_anchored_controller.protocol import pack_rollout,rollout_record
from real_trace_replay.exp6_real_trace.window import WindowLP

from .menus import BASE,ENERGY,MENU_METHODS,RANDOM,build,dispatch


def method_set(bits,anchors=(ENERGY,),base=BASE):
    return [(m,0,"causal") for m in base]+[(m,b,a) for a in anchors for m in MENU_METHODS for b in bits]


def seed_of(*args):
    return np.random.default_rng([20261209,*args])


def single(caps,ends,d,targets,methods,seed):
    t=Transport(caps,ends,targets.shape[1]-1)
    p=float(targets[0,0])
    require(np.max(np.abs(targets[:,0]-p))<PHYSICAL_TOL,"single step first total mismatch")
    lo,hi=np.maximum(0.,d-ends*caps),np.minimum(caps,d)
    bounds=lo,hi
    clock_rng=seed_of(*seed)
    arrays={}
    scores,codes=[],[]
    audits=[]
    build_ms,counts=[],[]
    for k,(m,b,anchor) in enumerate(methods):
        begin=perf_counter()
        if b==0:
            menu=dispatch(m,caps,ends,d,p,bounds)[None]
        else:
            menu=build(m,caps,ends,d,p,b,anchor,seed_of(87,0) if m==RANDOM else None,bounds)
        build_ms.append(1000*(perf_counter()-begin))
        counts.append(len(menu))
        require(action_error(menu,p,lo,hi)<PHYSICAL_TOL,("single menu primal",m,b))
        arrays[f"menu_{k}"]=menu
    # De-duplicate across methods to evaluate the same action only once.
    all_actions,index=np.unique(np.vstack([arrays[f"menu_{i}"] for i in range(len(methods))]),axis=0,return_inverse=True)
    tail=np.maximum(0.,d-all_actions)
    errors=cross_values(t,tail,targets[:,1:])
    i0=0
    for k,(m,b,anchor) in enumerate(methods):
        menu=arrays[f"menu_{k}"]
        grid=errors[index[i0:i0+len(menu)]]
        i0+=len(menu)
        selected=np.array([select_anchored_code(menu,s,menu[0])[0] for s in grid.T],dtype=np.int16)
        scores.append(grid[selected,np.arange(len(selected))])
        codes.append(selected)
        if b>0:
            a=arrays[f"menu_{methods.index((anchor,0,'causal'))}"][0]
            require(np.array_equal(menu[0],a),("anchor differs",m,anchor))
        # Check each method/anchor's largest budget plus all distinct causal rules.
        group_max=max(x[1] for x in methods if x[0]==m and x[2]==anchor)
        if b==group_max:
            j=int(clock_rng.integers(len(targets)))
            q=int(clock_rng.integers(len(menu)))
            direct=t.direct_minimax(np.maximum(0.,d-menu[q]),targets[j,1:])
            audits.append(abs(float(grid[q,j])-direct))
    errors=np.stack(scores)
    silent=np.stack(codes)
    comparisons=0
    high=0.
    for k,(m,b,anchor) in enumerate(methods):
        if b:
            delta=float(np.max(errors[k]-errors[methods.index((anchor,0,"causal"))],initial=0.))
            require(delta<=1e-12,("same-anchor no-regression violated",m,b,anchor,delta))
            comparisons+=len(targets)
            high=max(high,delta)
    gap=max(audits,default=0.)
    require(gap<1e-9,("single-step projected and sparse LP mismatch",gap))
    return {**arrays,"errors":errors,"codes":silent,"target":targets}, {
        "menu_build_ms":build_ms,"menu_sizes":counts,"anchor_checks":comparisons,
        "max_anchor_deficit":high,"direct_minimax_checks":len(audits),"direct_minimax_gap":gap,
    }


def select_static(t,c,e,d,p,lo,hi,target,method,bits,anchor,slot):
    anchor_lo=np.minimum(lo,hi)
    start=np.stack([dispatch(anchor,c,e,one,total,(l,h))
                    for one,total,l,h in zip(d,p,anchor_lo,hi,strict=True)])
    code=np.zeros(len(d),dtype=np.int16)
    if target.shape[1]==0:
        return start,code,0,0
    eligible=np.flatnonzero(np.minimum(p-anchor_lo.sum(axis=1),hi.sum(axis=1)-p)>1e-12)
    if not len(eligible):
        return start,code,0,0
    score=values(t,np.maximum(0.,d[eligible]-start[eligible]),target[eligible])
    need=eligible[score>TIE_TOL]
    if not len(need):
        return start,code,len(eligible),0
    menus=[build(method,c,e,d[i],p[i],bits,anchor,
                 seed_of(87,slot) if method==RANDOM else None,(lo[i],hi[i])) for i in need]
    lengths=np.array([len(menu)-1 for menu in menus])
    owners=np.repeat(need,lengths)
    if not len(owners):
        return start,code,len(eligible),len(need)
    candidates=np.vstack([menu[1:] for menu in menus])
    other=values(t,np.maximum(0.,d[owners]-candidates),target[owners])
    pos=0
    for index,l,menu,s0 in zip(need,lengths,menus,score[score>TIE_TOL],strict=True):
        require(np.array_equal(menu[0],start[index]),"dynamic-case anchor rule changed")
        c1,_=select_anchored_code(menu,np.r_[s0,other[pos:pos+l]],menu[0])
        start[index]=menu[c1]
        code[index]=c1
        pos+=l
    return start,code,len(eligible)+len(owners),len(need)


def static(caps,ends,demand,targets,methods,slot_hours=1.):
    m,ncases,n=len(methods),len(targets),len(caps)
    slots=targets.shape[1]
    remaining=np.broadcast_to(demand,(m,ncases,n)).copy()
    plans=np.zeros((m,ncases,slots,n))
    codes=np.zeros((m,ncases,slots),dtype=np.int16)
    dispatched=np.zeros_like(codes,dtype=float)
    bounds_min=np.zeros_like(dispatched)
    bounds_max=np.zeros_like(dispatched)
    times=np.zeros(m)
    largest=0.
    score_calls,builds=0,0
    cap_matrix=(ends[None]>=np.arange(slots)[:,None])*caps
    for t,live in enumerate(cap_matrix>0):
        if not live.any():
            continue
        e,c=ends[live]-t,caps[live]
        transport=Transport(c,e,slots-1-t)
        for k,(method,b,anchor) in enumerate(methods):
            before=perf_counter()
            d=remaining[k][:,live]
            hi=np.minimum(c,d)
            lo=np.maximum(0.,d-c*e)
            lower,upper=lo.sum(axis=1),hi.sum(axis=1)
            p=np.clip(targets[:,t],lower,upper)
            if b==0:
                a=np.stack([dispatch(method,c,e,x,total,(l,h)) for x,total,l,h in
                            zip(d,p,lo,hi,strict=True)])
            else:
                a,used,checks,filled=select_static(transport,c,e,d,p,lo,hi,targets[:,t+1:],method,b,anchor,t)
                codes[k,:,t]=used
                score_calls+=checks
                builds+=filled
            largest=max(largest,action_error(a,p,lo,hi))
            remaining[k][:,live]=np.maximum(0.,d-a)
            plans[k,:,t][:,live]=a
            dispatched[k,:,t],bounds_min[k,:,t],bounds_max[k,:,t]=p,lower,upper
            times[k]+=perf_counter()-before
    cap=cap_matrix.sum(axis=1)
    meta={"sub_capacity_kw":float(caps.sum()/slot_hours),"opening_capacity_kw":float(cap[0]/slot_hours),
          "elapsed_s":times.tolist(),"active_slots":int(np.count_nonzero(cap)),"target_count":ncases,
          "max_current_residual":largest,"score_calls":score_calls,"complete_public_menus_built":builds,
          "hold_rule":"When the anchor score is at most tie_tol, its choice is known before evaluating or building the rest of the menu."}
    data,meta=rollout_record(plans,codes,cap_matrix,demand,targets,slot_hours,meta)
    data.update({"dispatched":dispatched,"lower_total":bounds_min,"upper_total":bounds_max})
    return pack_rollout(data,meta),meta


def dynamic(capacity,demand,target,caps,methods,site_capacity_kw,slot_hours=.5):
    n,slots=capacity.shape
    m=len(methods)
    rest=np.broadcast_to(demand,(m,n)).copy()
    plans=np.zeros((m,1,slots,n))
    codes=np.zeros((m,1,slots),dtype=np.int16)
    dispatched=np.zeros_like(codes,dtype=float)
    bounds_min=np.zeros_like(dispatched)
    bounds_max=np.zeros_like(dispatched)
    times=np.zeros(m)
    last=slots-1-(capacity>0)[:,::-1].argmax(axis=1)
    largest=0.
    score_calls,builds=0,0
    for t,cap in enumerate(capacity.T):
        live=cap>0.
        if not live.any():
            continue
        e,c=last[live]-t,caps[live]
        future=capacity[live,t+1:].sum(axis=1)
        encoder=WindowLP(capacity[:,t+1:])
        for k,(method,b,anchor) in enumerate(methods):
            before=perf_counter()
            d=rest[k,live]
            hi=np.minimum(cap[live],d)
            lo=np.minimum(hi,np.maximum(0.,d-future))
            lower,upper=lo.sum(),hi.sum()
            p=float(np.clip(target[t],lower,upper))
            if b==0:
                a=dispatch(method,c,e,d,p,(lo,hi))
            else:
                a=dispatch(anchor,c,e,d,p,(lo,hi))
                if t<slots-1 and min(p-lower,upper-p)>1e-12:
                    r=rest[k].copy()
                    r[live]=np.maximum(0.,d-a)
                    s=encoder.minimax(r,target[t+1:])
                    score_calls+=1
                    if s>TIE_TOL:
                        menu=build(method,c,e,d,p,b,anchor,
                                   seed_of(87,t) if method==RANDOM else None,(lo,hi))
                        builds+=1
                        require(np.array_equal(menu[0],a),"clipped anchor differs")
                        score=[s]
                        for point in menu[1:]:
                            r[live]=np.maximum(0.,d-point)
                            score.append(encoder.minimax(r,target[t+1:]))
                            score_calls+=1
                        k_code,_=select_anchored_code(menu,score,a)
                        a=menu[k_code]
                        codes[k,0,t]=k_code
            largest=max(largest,action_error(a,p,lo,hi))
            rest[k,live]=np.maximum(0.,d-a)
            plans[k,0,t,live]=a
            dispatched[k,0,t],bounds_min[k,0,t],bounds_max[k,0,t]=p,lower,upper
            times[k]+=perf_counter()-before
    online=capacity.sum(axis=0)
    meta={"sub_capacity_kw":site_capacity_kw,"opening_capacity_kw":float(online[0]/slot_hours),
          "elapsed_s":times.tolist(),"active_slots":int(np.count_nonzero(online)),"target_count":1,
          "max_current_residual":largest,"score_calls":score_calls,"complete_public_menus_built":builds}
    data,meta=rollout_record(plans,codes,capacity.T,demand,target[None],slot_hours,meta)
    data.update({"dispatched":dispatched,"lower_total":bounds_min,"upper_total":bounds_max})
    return pack_rollout(data,meta),meta
