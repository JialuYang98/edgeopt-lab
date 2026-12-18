"""Pilot scaling experiment: larger, out-of-training-range instances."""
import argparse,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from edgeopt.instance import generate
from edgeopt.learning import FEATURE_NAMES,predict_seed,greedy_seed,random_seed
from edgeopt.solver import oracle,benders

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",default="results");ap.add_argument("--limit",type=float,default=12.);args=ap.parse_args()
    out=Path(args.out)
    df=pd.read_csv(out/"training_features.csv")
    clf=RandomForestClassifier(n_estimators=180,min_samples_leaf=3,max_features="sqrt",random_state=19,n_jobs=1,
        class_weight="balanced").fit(df[FEATURE_NAMES].to_numpy(),df.open)
    rows=[]
    for seed,n,m,s in [(2000,16,30,8),(2001,20,36,10),(2002,24,44,12)]:
        ins=generate(seed,n,m,s)
        r=oracle(ins,time_limit=args.limit)
        ref=r.objective if r.status=="optimal" else np.nan
        variants=[("extensive_form",None,0.)]
        for name,fn in [("cold",lambda:None),("random_seed",lambda:random_seed(ins,df.open.mean())),
                        ("greedy_seed",lambda:greedy_seed(ins)),("ml_seed",lambda:predict_seed(clf,ins)[0])]:
            t=time.perf_counter();x=fn();variants.append((name,x,time.perf_counter()-t))
        for name,x,pre in variants:
            res=r if name=="extensive_form" else benders(ins,[] if x is None else [x],method=name,time_limit=args.limit)
            if name!="extensive_form" and res.status=="optimal" and r.status=="optimal" and abs(res.objective-ref)>1e-4:
                raise RuntimeError(f"Independent exact methods disagree for seed {seed}")
            rows.append({"seed":seed,"candidate_sites":n,"zones":m,"scenarios":s,"method":name,"status":res.status,
                         "runtime_s":res.runtime_s+pre,"objective":res.objective,"lower_bound":res.lower_bound,
                         "gap_pct":res.gap*100,"oracle_objective":ref,"oracle_regret_pct":100*(res.objective-ref)/ref,
                         "iterations":res.iterations if name!="extensive_form" else None,
                         "recourse_solves":res.recourse_solves if name!="extensive_form" else None})
            print(f"STRESS seed={seed} n={n} {name:14s} status={res.status} time={res.runtime_s:.2f}s gap={100*res.gap:.3f}%",flush=True)
            pd.DataFrame(rows).to_csv(out/"stress.csv",index=False)
if __name__=="__main__":main()
