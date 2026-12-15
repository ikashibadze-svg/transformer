import argparse,random,time,json,statistics
import torch
import torch.nn.functional as F
from e10_dimensionality import Model

def run(seed,mode,a):
    rng=random.Random(seed)
    ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    rows=torch.tensor([[ids[i],c,(i>>(c%5))&1] for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([[ids[i],0,i&1] for i in sorted(held)])
    torch.manual_seed(seed+100);m=Model(2)
    gen=torch.Generator().manual_seed(seed+200)
    start=time.perf_counter()
    if mode!='random':
        x=torch.full((32,32),float('nan'))
        x[rows[:,0],rows[:,1]]=rows[:,2].float()
        if mode in ['con','shuffled']:
            reps=[]
            for c in range(32):
                v=x[:,c]
                for j,r in enumerate(reps):
                    mask=v.isfinite() & r.isfinite()
                    if int(mask.sum())<8:continue
                    eq=bool((v[mask]==r[mask]).all())
                    inv=bool((v[mask]==1-r[mask]).all())
                    if eq or inv:
                        reps[j]=torch.where(r.isfinite(),r,v if eq else 1-v)
                        break
                else:reps.append(v.clone())
            z=torch.nan_to_num(torch.stack(reps,1),nan=.5)
        else:
            z=torch.nan_to_num(x,nan=.5)
            if mode=='svd':
                u,s,v=torch.linalg.svd(z-z.mean(0),full_matrices=False)
                keep=s>1e-5*s.max()
                z=u[:,keep]*s[keep]
        z=z-z.mean(0)
        if mode=='shuffled':
            z=z[torch.randperm(32,generator=torch.Generator().manual_seed(seed+700))]
        # Same random projection and RMS normalization for structured modes.
        g=torch.Generator().manual_seed(seed+800)
        q=torch.linalg.qr(torch.randn(48,48,generator=g)).Q
        z=z@q[:z.shape[1]]
        z=z/z.square().mean().sqrt().clamp_min(1e-8)
        with torch.no_grad():
            z=z*m.e.weight[:32].square().mean().sqrt()
            m.e.weight[:32].copy_(z)
    prep=time.perf_counter()-start
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    def acc(d):
        inp=torch.stack([d[:,0],32+d[:,1]],1)
        return float((m(inp)[:,-1].argmax(-1)==64+2*d[:,1]+d[:,2]).float().mean())
    def analogy():
        z=m(torch.arange(32).view(-1,1),True)[-1][:,0]
        correct=total=0
        for j in range(5):
            pairs=[(i,i|(1<<j)) for i in range(32) if not(i>>j&1)]
            ref=[z[ids[v]]-z[ids[u]] for u,v in pairs if u not in held and v not in held]
            if not ref:continue
            off=torch.stack(ref).mean(0)
            for u,v in pairs:
                if (u in held)==(v in held):continue
                src,dst,sign=(u,v,1) if v in held else (v,u,-1)
                sim=F.cosine_similarity(z,(z[ids[src]]+sign*off)[None],dim=-1)
                sim[ids[src]]=-2
                correct+=int(sim.argmax()==ids[dst]);total+=1
        return correct/max(total,1)
    hits={}; streak={}; train_time=0.; checkpoints={0,10,25,50,75,100}
    checkpoints.update(range(125,a.steps+1,25));checkpoints.add(a.steps)
    for step in range(a.steps+1):
        if step:
            t=time.perf_counter()
            b=rows[torch.randint(len(rows),(32,),generator=gen)]
            inp=torch.stack([b[:,0],32+b[:,1]],1)
            loss=F.cross_entropy(m(inp)[:,-1],64+2*b[:,1]+b[:,2])
            opt.zero_grad();loss.backward();opt.step()
            train_time+=time.perf_counter()-t
        if step not in checkpoints:continue
        with torch.no_grad():
            tr=acc(rows);te=acc(test);an=analogy()
        for key,ok in [('train95',tr>=.95),('prediction',tr>=.99 and te==1),('joint',tr>=.99 and te==1 and an>=.8)]:
            streak[key]=streak.get(key,0)+1 if ok else 0
            if streak[key]>=3 and key not in hits:
                hits[key]=dict(step=step,tokens=step*64,compute_seconds=prep+train_time,wall_seconds=time.perf_counter()-start)
        row=dict(seed=seed,mode=mode,step=step,train=tr,test=te,analogy=an,prep_seconds=prep,train_seconds=train_time,wall_seconds=time.perf_counter()-start,hits=hits.copy())
        with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=10)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e14.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    modes=['random','statistical','svd','con','shuffled']
    rs=[run(s,m,a) for s in range(a.seed_start,a.seed_start+a.seeds) for m in modes]
    for m in modes:
        r=[v for v in rs if v['mode']==m]
        print('SUMMARY',m,'test',statistics.mean(v['test'] for v in r),'analogy',statistics.mean(v['analogy'] for v in r),'prep',statistics.mean(v['prep_seconds'] for v in r),flush=True)
        for key in ['train95','prediction','joint']:
            h=[v['hits'][key] for v in r if key in v['hits']]
            print(key,'reached',len(h),'/',len(r),'mean_steps',statistics.mean(v['step'] for v in h) if h else None,'mean_compute_seconds',statistics.mean(v['compute_seconds'] for v in h) if h else None,'mean_wall_seconds',statistics.mean(v['wall_seconds'] for v in h) if h else None,flush=True)
