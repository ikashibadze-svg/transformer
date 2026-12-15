"""Paired CSI Full benchmark: change acquisition budget only.
Reuse E14.2 implementation verbatim except the observation matrix source.
No additional QKV changes. Run on fresh seeds.
"""
import argparse, inspect, json, statistics
import e14_2_components as base
import torch

source=inspect.getsource(base.run)
needle="x=torch.full((32,32),float('nan'));x[rows[:,0],rows[:,1]]=rows[:,2].float()"
assert source.count(needle)==1, "Unexpected E14.2 source; refusing to change baseline"
replacement="""x=torch.full((32,32),float('nan'))
            if a.budget==1.0:
                subset=rows
            else:
                ag=torch.Generator().manual_seed(seed+600)
                subset=rows[torch.randperm(len(rows),generator=ag)[:round(len(rows)*a.budget)]]
            x[subset[:,0],subset[:,1]]=subset[:,2].float()"""
namespace=dict(vars(base))
exec(compile(source.replace(needle,replacement),"<budget-only>","exec"),namespace)
run=namespace["run"]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--seeds",type=int,default=5)
    p.add_argument("--seed-start",type=int,default=50)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--output",default="e15_2.jsonl")
    a=p.parse_args();torch.set_num_threads(a.threads)
    configs=[("random",1.),("full",1.),("full",.5),("full",.75)]
    results={}
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode,budget in configs[i%len(configs):]+configs[:i%len(configs)]:
            a.budget=budget
            # Separate logs so configurations cannot be confused.
            original=a.output
            a.output=original+"."+mode+"."+str(budget)+"."+str(seed)
            open(a.output,"w").close()
            r=run(seed,mode,a)
            a.output=original
            r["budget"]=budget
            results[seed,mode,budget]=r
    with open(a.output,"w") as f:
        for r in results.values():f.write(json.dumps(r)+"\n")
    for mode,budget in configs:
        rs=[results[s,mode,budget] for s in range(a.seed_start,a.seed_start+a.seeds)]
        print("SUMMARY",mode,budget,"final_test",statistics.mean(r["test"] for r in rs),"final_analogy",statistics.mean(r["analogy"] for r in rs),flush=True)
        for key in ["prediction","joint"]:
            hs=[r["hits"][key] for r in rs if key in r["hits"]]
            print(key,"reached",len(hs),"/",len(rs),"steps",statistics.mean(h["step"] for h in hs) if hs else None,"compute",statistics.mean(h["compute_seconds"] for h in hs) if hs else None,flush=True)
    for budget in [.5,.75]:
        pairs=[(results[s,"full",1.],results[s,"full",budget]) for s in range(a.seed_start,a.seed_start+a.seeds)]
        for key in ["prediction","joint"]:
            valid=[(b["hits"][key]["compute_seconds"],c["hits"][key]["compute_seconds"]) for b,c in pairs if key in b["hits"] and key in c["hits"]]
            print("PAIRED",budget,key,"complete",len(valid),"wins",sum(c<b for b,c in valid),"speedup",sum(b for b,c in valid)/sum(c for b,c in valid) if valid else None,flush=True)
        # Do not promote on timing alone or on incomplete runs.
        ok=all("joint" in b["hits"] and "joint" in c["hits"] and c["test"]>=b["test"] and c["analogy"]>=b["analogy"] for b,c in pairs)
        if ok:
            bt=[b["hits"]["joint"]["compute_seconds"] for b,c in pairs]
            ct=[c["hits"]["joint"]["compute_seconds"] for b,c in pairs]
            ok=sum(ct)<=.95*sum(bt) and sum(c<b for b,c in zip(bt,ct))>=.8*len(bt)
        print("PROMOTION",budget,"candidate" if ok else "retain_full_baseline",flush=True)
