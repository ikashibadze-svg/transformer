import argparse,random,time,json,statistics
import torch
import torch.nn.functional as F
from e10_dimensionality import Model

def run(seed,mode,n,budget,a):
    rng=random.Random(seed);ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    rows=torch.tensor([[ids[i],c,(i>>(c%5))&1] for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([[ids[i],0,i&1] for i in sorted(held)])
    torch.manual_seed(seed+100);m=Model(2)
    gen=torch.Generator().manual_seed(seed+200)
    start=time.perf_counter()
    acquired=0;coverage=0.;observations=0
    with torch.no_grad():
        if n:
            g=torch.Generator().manual_seed(seed+600)
            subset=rows[torch.randperm(len(rows),generator=g)[:round(len(rows)*budget)]]
            observations=len(subset)
            x=torch.full((32,32),float('nan'));x[subset[:,0],subset[:,1]]=subset[:,2].float()
            if mode=='con':
                reps=[]
                for c in torch.randperm(32,generator=g).tolist():
                    v=x[:,c]
                    if int(v.isfinite().sum())<8:continue
                    for j,r in enumerate(reps):
                        mask=v.isfinite() & r.isfinite()
                        if int(mask.sum())<8:continue
                        eq=bool((v[mask]==r[mask]).all());inv=bool((v[mask]==1-r[mask]).all())
                        if eq or inv:
                            reps[j]=torch.where(r.isfinite(),r,v if eq else 1-v);break
                    else:reps.append(v.clone())
                reps.sort(key=lambda r:int(r.isfinite().sum()),reverse=True)
                acquired=min(n,len(reps))
                if acquired:
                    raw=torch.stack(reps[:acquired],1);coverage=float(raw.isfinite().float().mean())
                    z=torch.nan_to_num(raw-.5,nan=0.)
            else:
                raw=torch.nan_to_num(x-.5,nan=0.)
                u,s,v=torch.linalg.svd(raw-raw.mean(0),full_matrices=False)
                acquired=min(n,int((s>1e-5*s.max()).sum()))
                coverage=float(x.isfinite().float().mean())
                z=u[:,:acquired]*s[:acquired]
            if acquired:
                q=torch.linalg.qr(torch.randn(48,48,generator=torch.Generator().manual_seed(seed+800))).Q
                # Preserve random geometry in unacquired dimensions.
                old=m.e.weight[:32].clone()
                basis=q[:acquired]
                z=z-z.mean(0)
                z=z/z.square().mean().sqrt().clamp_min(1e-8)*old.square().mean().sqrt()
                new=old-(old@basis.T)@basis+z@basis
                m.e.weight[:32].copy_(new/new.square().mean().sqrt()*old.square().mean().sqrt())
    prep=time.perf_counter()-start
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    def inputs(d):return torch.stack([d[:,0],32+d[:,1]],1)
    def targets(d):return 64+2*d[:,1]+d[:,2]
    def acc(d):return float((m(inputs(d))[:,-1].argmax(-1)==targets(d)).float().mean())
    def analogy():
        z=m(torch.arange(32).view(-1,1),True)[-1][:,0];correct=total=0
        for j in range(5):
            pairs=[(i,i|(1<<j)) for i in range(32) if not(i>>j&1)]
            ref=[z[ids[v]]-z[ids[u]] for u,v in pairs if u not in held and v not in held]
            if not ref:continue
            off=torch.stack(ref).mean(0)
            for u,v in pairs:
                if (u in held)==(v in held):continue
                src,dst,sign=(u,v,1) if v in held else (v,u,-1)
                sim=F.cosine_similarity(z,(z[ids[src]]+sign*off)[None],dim=-1);sim[ids[src]]=-2
                correct+=int(sim.argmax()==ids[dst]);total+=1
        return correct/max(total,1)
    hits={};streak={};train_time=0.
    for step in range(a.steps+1):
        if step:
            t=time.perf_counter();b=rows[torch.randint(len(rows),(32,),generator=gen)]
            loss=F.cross_entropy(m(inputs(b))[:,-1],targets(b))
            opt.zero_grad();loss.backward();opt.step();train_time+=time.perf_counter()-t
        if step%25 and step!=a.steps:continue
        with torch.no_grad():tr=acc(rows);te=acc(test);an=analogy()
        for key,ok in [('train95',tr>=.95),('prediction',tr>=.99 and te==1),('joint',tr>=.99 and te==1 and an>=.8)]:
            streak[key]=streak.get(key,0)+1 if ok else 0
            if streak[key]>=3 and key not in hits:hits[key]=dict(step=step,compute_seconds=prep+train_time,wall_seconds=time.perf_counter()-start)
        row=dict(seed=seed,mode=mode,n=n,budget=budget,acquired=acquired,coverage=coverage,observations=observations,step=step,train=tr,test=te,analogy=an,prep_seconds=prep,hits=hits.copy())
        with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True);return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=40);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--budgets',default='.25,.5,1');p.add_argument('--output',default='e15.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads);open(a.output,'w').close()
    budgets=list(map(float,a.budgets.split(',')))
    configs=[('random',0,0.)]+[(mode,n,1.) for mode in ['con','svd'] for n in range(1,6)]+[(mode,5,b) for mode in ['con','svd'] for b in budgets if b!=1.]
    rs=[]
    for i,s in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode,n,b in configs[i%len(configs):]+configs[:i%len(configs)]:rs.append(run(s,mode,n,b,a))
    for mode,n,b in configs:
        r=[v for v in rs if (v['mode'],v['n'],v['budget'])==(mode,n,b)]
        print('SUMMARY',mode,n,b,json.dumps({k:statistics.mean(v[k] for v in r) for k in ['acquired','coverage','observations','test','analogy','prep_seconds']}),flush=True)
        for key in ['train95','prediction','joint']:
            h=[v['hits'][key] for v in r if key in v['hits']]
            print(key,'reached',len(h),'/',len(r),'mean_steps',statistics.mean(v['step'] for v in h) if h else None,'mean_compute_seconds',statistics.mean(v['compute_seconds'] for v in h) if h else None,flush=True)
