"""Exact deterministic equivalent and multi-cut Benders using SciPy/HiGHS."""
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import milp, linprog, Bounds, LinearConstraint
from scipy.sparse import coo_matrix, csr_matrix, vstack, lil_matrix

@dataclass
class SolveResult:
    method: str
    objective: float
    lower_bound: float
    gap: float
    runtime_s: float
    iterations: int
    recourse_solves: int
    x: list
    fallback_share: float
    status: str
    trace: list

class Recourse:
    def __init__(self, ins):
        self.ins = ins
        self.i, self.j = np.where(ins.allowed)
        e = len(self.i)
        self.aeq = coo_matrix((np.ones(e+ins.m),
            (np.r_[self.i,np.arange(ins.m)],np.arange(e+ins.m))),
            shape=(ins.m,e+ins.m)).tocsr()
        self.aub = coo_matrix((np.ones(e),(self.j,np.arange(e))),
            shape=(ins.n,e+ins.m)).tocsr()
        self.c = np.r_[ins.cost[self.i,self.j],np.full(ins.m,ins.penalty)]
        self.e = e

    def eval(self, x, s):
        ins=self.ins
        r=linprog(self.c, A_ub=self.aub, b_ub=ins.capacity*x, A_eq=self.aeq,
                  b_eq=ins.demand[s],bounds=(0,None),method="highs")
        if not r.success: raise RuntimeError(r.message)
        intercept = float(r.eqlin.marginals @ ins.demand[s])
        slope = r.ineqlin.marginals * ins.capacity
        if not np.isclose(intercept+slope@x,r.fun,atol=1e-6):
            raise RuntimeError("Dual cut verification failed")
        return float(r.fun),intercept,slope,float(r.x[self.e:].sum())

    def all(self,x):
        q=[]; cuts=[]; fallback=0.
        for s in range(self.ins.s):
            val, intercept, slope, fb = self.eval(x,s)
            q.append(val); cuts.append((s,intercept,slope)); fallback+=fb
        return float(self.ins.fixed@x+np.mean(q)),cuts,fallback/self.ins.demand.sum()

def oracle(ins, time_limit=60.0):
    """Independent deterministic-equivalent extensive-form MILP."""
    t=time.perf_counter()
    rec=Recourse(ins)
    n,m,S,e=ins.n,ins.m,ins.s,rec.e
    k=e+m
    nv=n+S*k
    c=np.r_[ins.fixed,np.tile(rec.c/S,S)]
    mat=lil_matrix((S*(m+n),nv))
    lo=[];hi=[]
    for s in range(S):
        base=s*(m+n); start=n+s*k
        mat[base:base+m,start:start+k]=rec.aeq
        mat[base+m:base+m+n,start:start+k]=rec.aub
        mat[base+m:base+m+n,:n]=-np.diag(ins.capacity)
        lo.extend(ins.demand[s]);lo.extend([-np.inf]*n)
        hi.extend(ins.demand[s]);hi.extend([0.]*n)
    r=milp(c,integrality=np.r_[np.ones(n),np.zeros(S*k)],
        bounds=Bounds(np.zeros(nv),np.r_[np.ones(n),np.full(S*k,np.inf)]),
        constraints=LinearConstraint(mat.tocsr(),lo,hi),
        options={"time_limit":time_limit,"mip_rel_gap":1e-8})
    if r.x is None: raise RuntimeError("Oracle has no feasible solution: "+r.message)
    x=np.rint(r.x[:n]).astype(int)
    fb=sum(r.x[n+s*k+e:n+(s+1)*k].sum() for s in range(S))/ins.demand.sum()
    lb=float(r.mip_dual_bound)
    return SolveResult("extensive_form",float(r.fun),lb,
        max(0.,(r.fun-lb)/max(1.,abs(r.fun))),time.perf_counter()-t,0,0,
        x.tolist(),float(fb),"optimal" if r.status==0 else "limit",[])

def benders(ins, seeds=(), method="cold", max_iter=250, time_limit=60., tol=1e-7):
    """Every added cut is dual-valid. A learned seed only changes initialization."""
    t=time.perf_counter();rec=Recourse(ins);n,S=ins.n,ins.s
    rows=[];lower=[];ub=np.inf;lb=0.;best=None;bestfb=None;calls=0;trace=[]
    evaluated={}
    def evaluate(x):
        nonlocal ub,best,bestfb,calls
        key=tuple(np.asarray(x,dtype=int))
        if key in evaluated:return evaluated[key]
        obj,cuts,fb = rec.all(np.array(key)); calls+=S
        for s,a,b in cuts:
            row=np.zeros(n+S);row[:n]=-b;row[n+s]=1
            rows.append(row);lower.append(a)
        if obj < ub:
            ub=obj;best=[int(v) for v in key];bestfb=fb
        evaluated[key]=(obj,fb)
        return obj,fb
    for seed in seeds:
        a=np.asarray(seed)
        if a.shape != (n,) or not np.all(np.isin(a,[0,1])):
            raise ValueError("seed must be an n-vector of binary decisions")
        evaluate(a)
    c=np.r_[ins.fixed,np.full(S,1/S)]
    status="limit";it=0
    for it in range(1,max_iter+1):
        remaining=time_limit-(time.perf_counter()-t)
        if remaining<=0:break
        constr=None if not rows else LinearConstraint(csr_matrix(np.asarray(rows)),lower,np.inf)
        r=milp(c,integrality=np.r_[np.ones(n),np.zeros(S)],
            bounds=Bounds(np.zeros(n+S),np.r_[np.ones(n),np.full(S,np.inf)]),
            constraints=constr,options={"time_limit":max(.05,remaining),"mip_rel_gap":1e-9})
        if r.x is None:
            if best is None: raise RuntimeError("No feasible master solution: "+r.message)
            break
        # Use the valid solver dual bound, not the incumbent master objective.
        if r.mip_dual_bound is not None:
            lb=max(lb,float(r.mip_dual_bound))
        x=np.rint(r.x[:n]).astype(int)
        old=len(rows);evaluate(x)
        gap=max(0.,(ub-lb)/max(1.,abs(ub)))
        trace.append({"iteration":it,"lower_bound":float(lb),"upper_bound":float(ub),
                      "gap":float(gap),"recourse_solves":calls,"cuts":len(rows)})
        if gap <= tol:
            status="optimal";break
        # Repeated master point without valid convergence indicates limit or numerical issue.
        if len(rows)==old:
            status="stalled";break
    if best is None: raise RuntimeError("No feasible incumbent")
    return SolveResult(method,float(ub),float(lb),
        max(0.,(ub-lb)/max(1.,abs(ub))),time.perf_counter()-t,it,calls,
        best,float(bestfb),status,trace)
