#!/usr/bin/env python3
"""Train on disjoint synthetic instances, benchmark exact Benders variants."""
import argparse, json, time, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
from edgeopt.instance import generate
from edgeopt.solver import oracle, benders, Recourse
from edgeopt.learning import features, FEATURE_NAMES, fit, predict_seed, greedy_seed, random_seed

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results")
    p.add_argument("--quick",action="store_true",help="small smoke experiment (not the published results)")
    p.add_argument("--limit",default=35.,type=float,help="per solve wall time budget")
    args=p.parse_args(argv)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    train_count=12 if args.quick else 60
    test_count=3 if args.quick else 18
    rng=np.random.default_rng(19)
    train=[];labels=[];training_rows=[]
    begin=time.perf_counter()
    for idx in range(train_count):
        ins=generate(100+idx,int(rng.integers(7,12)),int(rng.integers(14,21)),int(rng.integers(4,8)))
        solution=oracle(ins, args.limit)
        if solution.status!="optimal": raise RuntimeError(f"Training oracle not exact for seed {ins.seed}")
        train.append(ins);labels.append(solution)
        for j,(feat,lab) in enumerate(zip(features(ins),solution.x)):
            training_rows.append({"instance_seed":ins.seed,"site":j,**dict(zip(FEATURE_NAMES,feat)),"open":lab})
        if (idx+1)%10==0 or idx+1==train_count: print(f"TRAIN {idx+1}/{train_count}",flush=True)
    fit_start=time.perf_counter();model=fit(train,labels);fit_time=time.perf_counter()-fit_start
    pd.DataFrame(training_rows).to_csv(out/"training_features.csv",index=False)
    training_time=time.perf_counter()-begin
    open_rate=np.mean(np.concatenate([np.array(r.x) for r in labels]))
    rows=[];site_rows=[];traces=[];seed_rows=[]
    for k in range(test_count):
        group=k%3
        n=[9,11,13][group];m=[17,20,24][group];s=[5,6,7][group]
        ins=generate(1000+k,n,m,s)
        exact=oracle(ins,args.limit)
        if exact.status!="optimal": raise RuntimeError(f"Test oracle not exact for seed {ins.seed}")
        t=time.perf_counter();ml,pred=predict_seed(model,ins);mlt=time.perf_counter()-t
        t=time.perf_counter();g=greedy_seed(ins);gt=time.perf_counter()-t
        t=time.perf_counter();rand=random_seed(ins,open_rate);rt=time.perf_counter()-t
        for j,(prob,p,y) in enumerate(zip(pred,ml,exact.x)):
            site_rows.append({"instance_seed":ins.seed,"site":j,"probability_open":prob,"predicted_open":p,"oracle_open":y,"greedy_open":int(g[j]),"random_open":int(rand[j])})
        variants=[("cold",None,0.),("random_seed",rand,rt),("greedy_seed",g,gt),("ml_seed",ml,mlt)]
        # Rotate execution order deterministically to reduce systematic timing-order artifacts.
        order=np.random.default_rng(9000+ins.seed).permutation(len(variants))
        for idx in order:
            name,seed,pre=variants[idx]
            result=benders(ins,[] if seed is None else [seed],name,time_limit=args.limit)
            base={**ins.describe(),"method":name,"runtime_s":result.runtime_s+pre,
                  "solver_runtime_s":result.runtime_s,"seed_generation_s":pre,"objective":result.objective,
                  "oracle_objective":exact.objective,"oracle_regret_pct":100*(result.objective-exact.objective)/exact.objective,
                  "lower_bound":result.lower_bound,"gap_pct":100*result.gap,"iterations":result.iterations,
                  "recourse_solves":result.recourse_solves,"opened_sites":sum(result.x),
                  "fallback_share_pct":100*result.fallback_share,"status":result.status}
            rows.append(base)
            for item in result.trace:traces.append({"instance_seed":ins.seed,"method":name,**item})
            if seed is not None:
                q,_,fb=Recourse(ins).all(seed)
                seed_rows.append({"instance_seed":ins.seed,"method":name,"seed_objective":q,"oracle_objective":exact.objective,
                                  "seed_regret_pct":100*(q-exact.objective)/exact.objective,"opened_sites":int(seed.sum()),
                                  "fallback_share_pct":100*fb})
            if result.status=="optimal" and abs(result.objective-exact.objective)>1e-4:
                raise RuntimeError(f"Exact methods disagree on {ins.seed}: {result.objective} vs {exact.objective}")
            print(f"TEST {k+1}/{test_count} seed={ins.seed} {name:12s} iterations={result.iterations:3d} time={result.runtime_s:.2f}s gap={100*result.gap:.4f}% {result.status}",flush=True)
        rows.append({**ins.describe(),"method":"extensive_form","runtime_s":exact.runtime_s,"solver_runtime_s":exact.runtime_s,
                     "seed_generation_s":0.,"objective":exact.objective,"oracle_objective":exact.objective,"oracle_regret_pct":0.,
                     "lower_bound":exact.lower_bound,"gap_pct":100*exact.gap,"iterations":None,"recourse_solves":None,
                     "opened_sites":sum(exact.x),"fallback_share_pct":100*exact.fallback_share,"status":exact.status})
        # Incremental checkpoints so an interrupted experiment still has data.
        pd.DataFrame(rows).to_csv(out/"benchmark.csv",index=False)
        pd.DataFrame(site_rows).to_csv(out/"test_predictions.csv",index=False)
        pd.DataFrame(traces).to_csv(out/"convergence.csv",index=False)
        pd.DataFrame(seed_rows).to_csv(out/"seed_quality.csv",index=False)
    pr=pd.DataFrame(site_rows)
    metrics={}
    for method in ("predicted_open","greedy_open","random_open"):
        metrics[method]={"balanced_accuracy":balanced_accuracy_score(pr.oracle_open,pr[method]),
                         "f1":f1_score(pr.oracle_open,pr[method],zero_division=0),
                         "precision":precision_score(pr.oracle_open,pr[method],zero_division=0),
                         "recall":recall_score(pr.oracle_open,pr[method],zero_division=0)}
    df=pd.DataFrame(rows)
    summary=(df.groupby("method").agg(instances=("seed","count"),optimal=("status",lambda x:(x=="optimal").sum()),
       median_runtime_s=("runtime_s","median"),mean_runtime_s=("runtime_s","mean"),
       median_iterations=("iterations","median"),mean_recourse_solves=("recourse_solves","mean"),
       max_gap_pct=("gap_pct","max"),max_oracle_regret_pct=("oracle_regret_pct","max"),
       median_fallback_share_pct=("fallback_share_pct","median")).reset_index())
    summary.to_csv(out/"summary.csv",index=False)
    meta={"train_instances":train_count,"test_instances":test_count,"train_seeds":[100,100+train_count-1],
          "test_seeds":[1000,1000+test_count-1],"test_site_counts":[9,11,13],"train_site_count_range":[7,11],
          "training_wall_time_s":training_time,"model_fit_s":fit_time,"training_open_rate":float(open_rate),
          "classification_metrics":metrics,"numpy":np.__version__,"scipy":scipy.__version__,"sklearn":sklearn.__version__,
          "python":platform.python_version(),"platform":platform.platform(),"time_limit_s":args.limit,
          "experimental_wall_time_s":time.perf_counter()-begin,"quick":args.quick,
          "caveats":["Synthetic edge workloads and modeled latency; no hardware measurements.","Training time excluded from online runtime and reported separately.","One run per paired seed; wall clock depends on hardware and load.","Site-level labels may not be unique when multiple first-stage optima exist."]}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(summary.to_string(index=False),flush=True)
    print(json.dumps(meta,indent=2),flush=True)

if __name__=="__main__":main()
