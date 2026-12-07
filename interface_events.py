"""Directed, uncensored prediction interfaces within observable label runs.

This is a separate evaluation protocol. It does not alter predictions or the
project's earlier forward-adjacent boundary score.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class InterfaceEvent:
    run: int
    from_layer: int
    to_layer: int
    depth: float
    row: int


def extract_interfaces(depths, truth, prediction, layer_count, max_gap_m=.5):
    """One well in native row order; unknown truth defines unscorable coverage."""
    md,y,p=np.asarray(depths),np.asarray(truth),np.asarray(prediction)
    if (md.ndim!=1 or y.ndim!=1 or p.ndim!=1 or md.shape!=y.shape or y.shape!=p.shape
        or not np.issubdtype(y.dtype,np.integer) or not np.issubdtype(p.dtype,np.integer)
        or not isinstance(layer_count,(int,np.integer)) or layer_count<2
        or not np.isfinite(md).all() or np.any(np.diff(md)<=0)
        or np.any((y!=-100)&((y<0)|(y>=layer_count)))
        or np.any((p<0)|(p>=layer_count))
        or not math.isfinite(max_gap_m) or max_gap_m<=0):
        raise ValueError('invalid observable interface row schema')
    known=y>=0
    gap=np.diff(md)>max_gap_m+1e-9
    both=known[:-1]&known[1:]
    eligible=both&~gap
    coverage={'full_rows':len(y),'known_rows':int(known.sum()),
              'eligible_edges':int(eligible.sum()),
              'edges_with_unknown_endpoint':int((~both).sum()),
              'known_edges_over_max_gap':int((both&gap).sum())}
    if not len(y):return [],[],coverage
    start=known&np.r_[True,(~known[:-1])|gap]
    run=np.maximum.accumulate(np.where(start,np.arange(len(y)),0))
    def events(labels):
        positions=np.flatnonzero(eligible&(labels[1:]!=labels[:-1]))+1
        return [InterfaceEvent(int(run[i]),int(labels[i-1]),int(labels[i]),float(md[i]),int(i)) for i in positions]
    return events(y),events(p),coverage


def match_interfaces(truth, prediction, tolerance_m):
    """Maximize valid one-to-one matches, then minimize their total MD error.

    Call per well. Matching stays within a known run and an exact directed pair.
    The cost of leaving either side unmatched dominates all valid residuals.
    """
    if not math.isfinite(tolerance_m) or tolerance_m<=0:
        raise ValueError('positive finite tolerance required')
    groups=[]
    for events in [truth,prediction]:
        grouped=defaultdict(list)
        seen=set()
        for i,e in enumerate(events):
            if (not isinstance(e,InterfaceEvent) or not math.isfinite(e.depth)
                or any(not isinstance(v,(int,np.integer)) or v<0 for v in [e.run,e.row,e.from_layer,e.to_layer])
                or e.from_layer==e.to_layer or e.row in seen):
                raise ValueError('invalid or duplicate interface event')
            seen.add(e.row)
            grouped[(e.run,e.from_layer,e.to_layer)].append(i)
        groups.append(grouped)
    matched=[]
    for key in sorted(groups[0].keys()&groups[1].keys()):
        ti,pi=groups[0][key],groups[1][key]
        a,b=len(ti),len(pi)
        distances=np.abs(np.array([truth[i].depth for i in ti])[:,None]-np.array([prediction[i].depth for i in pi])[None,:])
        dummy=(min(a,b)+1)*(tolerance_m+1.)
        forbidden=(a+b+1)*2*dummy
        cost=np.zeros((a+b,a+b),float)
        cost[:a,:b]=np.where(distances<=tolerance_m,distances,forbidden)
        cost[:a,b:]=dummy
        cost[a:,:b]=dummy
        rows,columns=linear_sum_assignment(cost)
        for r,c in zip(rows,columns):
            if r<a and c<b and distances[r,c]<=tolerance_m:
                matched.append((ti[r],pi[c],float(distances[r,c])))
    return sorted(matched)


def interface_metrics(truth,prediction,tolerance_m):
    matched=match_interfaces(truth,prediction,tolerance_m)
    tp=len(matched);npred=len(prediction);ntrue=len(truth)
    return {'tolerance_m':float(tolerance_m),'true_interfaces':ntrue,
            'predicted_interfaces':npred,'tp':tp,'fp':npred-tp,'fn':ntrue-tp,
            'precision':tp/npred if npred else 0.,'recall':tp/ntrue if ntrue else 0.,
            'f1':2*tp/(npred+ntrue) if npred+ntrue else 0.,
            'matched_mae_within_tolerance_m':float(np.mean([m[2] for m in matched])) if matched else None}
