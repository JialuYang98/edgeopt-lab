"""Bounded research-tool orchestration with an optional OpenAI-compatible LLM.

Offline demo executes known tools directly; it is NOT an LLM evaluation.
Live mode requires the user's own compatible endpoint/model/key.
"""
import argparse
import json
import os
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from .instance import generate
from .solver import benders,oracle
from .learning import FEATURE_NAMES,predict_seed,greedy_seed

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
SYSTEM="""You are an optimization research assistant for a synthetic AR/VR edge provisioning lab.
Use the provided tools for numerical claims. Do not invent data, runtime, guarantees, or hardware measurements.
Distinguish model assumptions, measured benchmark evidence, and hypotheses. Compare paired instances and distinguish an exact solution from a time-limited incumbent. The data are synthetic. No tool may access the internet, run shell commands, or change repository files.
Use at most five tool calls and cite the relevant seed or benchmark summary in your final answer.
If a tool fails or data are unavailable, say so. Prefer concise answers with trade-offs."""
SCHEMAS=[
 {"type":"function","function":{"name":"benchmark_summary","description":"Read measured benchmark summaries and paired comparison of Benders methods.","parameters":{"type":"object","properties":{},"additionalProperties":False}}},
 {"type":"function","function":{"name":"inspect_instance","description":"Inspect one reproducible synthetic instance.","parameters":{"type":"object","properties":{"seed":{"type":"integer","minimum":0,"maximum":99999},"n":{"type":"integer","minimum":5,"maximum":13},"m":{"type":"integer","minimum":8,"maximum":24},"s":{"type":"integer","minimum":2,"maximum":7}},"required":["seed","n","m","s"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"solve_instance","description":"Solve one synthetic instance with a named method; return status, bounds, elapsed time and fallback workload share.","parameters":{"type":"object","properties":{"seed":{"type":"integer","minimum":0,"maximum":99999},"n":{"type":"integer","minimum":5,"maximum":13},"m":{"type":"integer","minimum":8,"maximum":24},"s":{"type":"integer","minimum":2,"maximum":7},"method":{"type":"string","enum":["cold","greedy","ml","extensive_form"]}},"required":["seed","n","m","s","method"],"additionalProperties":False}}}
]

def checked_instance(a):
    keys={"seed":(0,99999),"n":(5,13),"m":(8,24),"s":(2,7)}
    for key,(lo,hi) in keys.items():
        v=a.get(key)
        if type(v) is not int or not lo<=v<=hi:raise ValueError(f"{key} must be integer in [{lo},{hi}]")
    return generate(**{k:a[k] for k in keys})

def json_clean(x):
    return json.loads(json.dumps(x,default=lambda o:o.item() if isinstance(o,np.generic) else str(o),allow_nan=False))

def dispatch(name,args,results=RESULTS):
    if not isinstance(args,dict):raise ValueError("arguments must be an object")
    if name=="benchmark_summary":
        if args:raise ValueError("benchmark_summary accepts no arguments")
        summary=pd.read_csv(results/"summary.csv").replace({np.nan:None})
        b=pd.read_csv(results/"benchmark.csv")
        pivot=b.pivot(index="seed",columns="method",values="runtime_s")
        paired={}
        for method in ["random_seed","greedy_seed","ml_seed"]:
            speed=(pivot.cold-pivot[method])/pivot.cold
            paired[method]={"median_relative_runtime_reduction_pct":float(100*speed.median()),
                            "instances_faster_than_cold":int((speed>0).sum()),
                            "paired_instances":len(speed)}
        return {"summary":summary.to_dict("records"),"paired_against_cold":paired,
                "metadata":json.loads((results/"metadata.json").read_text())}
    expected={"seed","n","m","s"} | ({"method"} if name=="solve_instance" else set())
    if name not in {"inspect_instance","solve_instance"}:raise ValueError("unknown tool")
    if set(args)!=expected:raise ValueError("unexpected/missing arguments")
    ins=checked_instance(args)
    if name=="inspect_instance":return ins.describe()
    method=args.get("method")
    if method=="extensive_form":r=oracle(ins,time_limit=10.)
    elif method=="cold":r=benders(ins,time_limit=10.)
    elif method=="greedy":r=benders(ins,[greedy_seed(ins)],method="greedy_seed",time_limit=10.)
    elif method=="ml":
        df=pd.read_csv(results/"training_features.csv")
        model=RandomForestClassifier(n_estimators=180,min_samples_leaf=3,max_features="sqrt",
              random_state=19,n_jobs=1,class_weight="balanced").fit(df[FEATURE_NAMES].to_numpy(),df.open)
        seed,_=predict_seed(model,ins)
        r=benders(ins,[seed],method="ml_seed",time_limit=10.)
    else:raise ValueError("unsupported method")
    return {"instance":ins.describe(),"method":r.method,"objective":r.objective,"lower_bound":r.lower_bound,
            "gap_pct":100*r.gap,"solver_runtime_s":r.runtime_s,"status":r.status,
            "opened_sites":sum(r.x),"fallback_share_pct":100*r.fallback_share,
            "iterations":r.iterations,"recourse_solves":r.recourse_solves,
            "note":"Synthetic problem; runtime excludes optional model fitting."}

def live(question, model, base_url, api_key, responder=None, results=RESULTS):
    """Model-driven tool loop (maximum five tool calls; no execution primitives)."""
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":question}]
    track=[];calls=0
    def request(msgs,tools):
        if responder:return responder(msgs,tools)
        payload={"model":model,"messages":msgs,"temperature":0}
        if tools:payload.update({"tools":tools,"tool_choice":"auto"})
        req=urllib.request.Request(base_url.rstrip("/")+"/chat/completions",
              data=json.dumps(payload).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+api_key},method="POST")
        with urllib.request.urlopen(req,timeout=45) as resp:
            return json.load(resp)["choices"][0]["message"]
    for _ in range(7):
        msg=request(messages,SCHEMAS if calls<5 else [])
        toolcalls=msg.get("tool_calls",[])
        if not toolcalls:return {"answer":msg.get("content",""),"tool_trace":track}
        # Retain only fields expected in the assistant message.
        messages.append({"role":"assistant","content":msg.get("content"),"tool_calls":toolcalls})
        for tc in toolcalls:
            name=tc["function"]["name"];raw=tc["function"].get("arguments","{}")
            try:
                if calls>=5:raise ValueError("tool call budget exhausted")
                args=json.loads(raw);calls+=1
                output=json_clean(dispatch(name,args,results))
            except Exception as exc:output={"error":str(exc)}
            track.append({"name":name,"arguments":raw,"output":output})
            messages.append({"role":"tool","tool_call_id":tc["id"],"content":json.dumps(output)})
    return {"answer":"Stopped at the tool/turn limit. Inspect tool results.", "tool_trace":track}

def offline_demo():
    specs=[("benchmark_summary",{}),
           ("inspect_instance",{"seed":1000,"n":9,"m":17,"s":5}),
           ("solve_instance",{"seed":1000,"n":9,"m":17,"s":5,"method":"ml"})]
    evidence=[{"tool":name,"args":args,"output":json_clean(dispatch(name,args))} for name,args in specs]
    return {"mode":"deterministic tool orchestration demo, not an LLM run","evidence":evidence}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--demo",action="store_true")
    p.add_argument("--question")
    args=p.parse_args()
    if args.demo:out=offline_demo()
    elif args.question:
        key=os.getenv("OPENAI_API_KEY");model=os.getenv("OPENAI_MODEL");base=os.getenv("OPENAI_BASE_URL","https://api.openai.com/v1")
        if not key or not model:p.error("Live mode needs OPENAI_API_KEY and OPENAI_MODEL. Use --demo for offline operation.")
        out=live(args.question,model,base,key)
    else:p.error("Choose --demo or --question")
    print(json.dumps(out,indent=2,allow_nan=False))
if __name__=="__main__":main()
