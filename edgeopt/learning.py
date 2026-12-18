"""Cross-instance supervised facility decision predictions and competing seeds."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEATURE_NAMES = [
    "capacity", "fixed_cost", "cost_per_capacity", "site_x", "site_y",
    "reachable_zones", "reachable_mean_demand", "reachable_peak_demand",
    "demand_weighted_link_cost", "nearest_site_distance",
    "exclusive_mean_demand", "demand_to_total_capacity", "nearby_site_capacity",
    "mean_cost_saving_vs_fallback",
]

def features(ins):
    mean=ins.demand.mean(axis=0)
    ds=np.linalg.norm(ins.sites[:,None,:]-ins.sites[None,:,:],axis=-1)
    np.fill_diagonal(ds,np.inf)
    reach=ins.allowed.astype(float)
    accessible=mean@reach
    maxd=(ins.demand@reach).max(axis=0)
    weighted=(mean[:,None]*reach*ins.cost).sum(axis=0)/np.maximum(accessible,1e-9)
    exclus=(mean*(reach.sum(axis=1)==1))@reach
    savings=(mean[:,None]*reach*np.maximum(0,ins.penalty-ins.cost)).sum(axis=0)/np.maximum(accessible,1e-9)
    return np.column_stack([ins.capacity,ins.fixed,ins.fixed/ins.capacity,ins.sites,
        reach.sum(axis=0),accessible,maxd,weighted,ds.min(axis=1),exclus,
        np.full(ins.n,mean.sum()/ins.capacity.sum()),(ds<.4)@ins.capacity,savings])

def fit(instances, solutions, seed=19):
    X=np.vstack([features(i) for i in instances])
    y=np.concatenate([np.asarray(r.x) for r in solutions])
    model=RandomForestClassifier(n_estimators=180,min_samples_leaf=3,
               max_features="sqrt",random_state=seed,n_jobs=1,class_weight="balanced")
    return model.fit(X,y)

def predict_seed(model,ins):
    prob=model.predict_proba(features(ins))
    p=prob[:,np.where(model.classes_==1)[0][0]] if 1 in model.classes_ else np.zeros(ins.n)
    return (p>=.5).astype(int),p

def greedy_seed(ins):
    """Capacity-aware greedy heuristic using mean demand and modeled savings."""
    residual=ins.demand.mean(axis=0).copy()
    open_=np.zeros(ins.n,dtype=int)
    for _ in range(ins.n):
        best=-np.inf; chosen=None; best_allocation=None
        for j in np.where(open_==0)[0]:
            rem=ins.capacity[j]; allocation=np.zeros(ins.m)
            for i in np.argsort(ins.cost[:,j]):
                if not ins.allowed[i,j]:continue
                a=min(rem,residual[i]);allocation[i]=a;rem-=a
                if rem<=1e-9:break
            saved=allocation@(ins.penalty-ins.cost[:,j])-ins.fixed[j]
            if saved>best:best=saved;chosen=j;best_allocation=allocation
        if chosen is None or best<=0:break
        open_[chosen]=1;residual-=best_allocation
    return open_

def random_seed(ins, rate):
    rng=np.random.default_rng(ins.seed+8080)
    return (rng.uniform(size=ins.n)<rate).astype(int)
