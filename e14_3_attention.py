import argparse,random,time,json,statistics
import torch
import torch.nn.functional as F
from e10_dimensionality import Model

def run(seed,mode,a):
    rng=random.Random(seed);ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    rows=torch.tensor([[ids[i],c,(i>>(c%5))&1] for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([[ids[i],0,i&1] for i in sorted(held)])
    torch.manual_seed(seed+100);m=Model(2)
    gen=torch.Generator().manual_seed(seed+200)
    start=time.perf_counter()
    def inputs(d):return torch.stack([d[:,0],32+d[:,1]],1)
    def targets(d):return 64+2*d[:,1]+d[:,2]
    with torch.no_grad():
        if mode!='random':
            x=torch.full((32,32),float('nan'));x[rows[:,0],rows[:,1]]=rows[:,2].float()
            q=torch.linalg.qr(torch.randn(48,48,generator=torch.Generator().manual_seed(seed+800))).Q
            if mode=='svd_full':
                raw=torch.nan_to_num(x,nan=.5);raw=raw-raw.mean(0)
                u,s,v=torch.linalg.svd(raw,full_matrices=False)
                k=int((s>1e-5*s.max()).sum())
                z=u[:,:k]*s[:k];cv=v[:k].T
            else:
                reps=[];mapping=[]
                for c in range(32):
                    v=x[:,c]
                    for j,r in enumerate(reps):
                        mask=v.isfinite() & r.isfinite()
                        if int(mask.sum())<8:continue
                        eq=bool((v[mask]==r[mask]).all());inv=bool((v[mask]==1-r[mask]).all())
                        if eq or inv:
                            reps[j]=torch.where(r.isfinite(),r,v if eq else 1-v)
                            mapping.append((j,1 if eq else -1));break
                    else:
                        mapping.append((len(reps),1));reps.append(v.clone())
                z=torch.nan_to_num(torch.stack(reps,1),nan=.5);z=z-z.mean(0);k=z.shape[1]
                cv=torch.zeros(32,k)
                for c,(j,sign) in enumerate(mapping):cv[c,j]=sign
                if mode=='shuffled_full':z=z[torch.randperm(32,generator=torch.Generator().manual_seed(seed+700))]
            basis=q[:k];proj=basis.T@basis
            z=z@basis;z=z/z.square().mean().sqrt().clamp_min(1e-8)*m.e.weight[:32].square().mean().sqrt()
            m.e.weight[:32].copy_(z)
            cvec=cv@basis;cvec=cvec/cvec.square().mean().sqrt().clamp_min(1e-8)
            old=m.e.weight[32:64].clone();mixed=old+cvec*old.square().mean().sqrt()
            m.e.weight[32:64].copy_(mixed/mixed.square().mean().sqrt()*old.square().mean().sqrt())
            def mix(w,p):
                n=w.norm();v=w+p*n/p.norm().clamp_min(1e-8);w.copy_(v/v.norm().clamp_min(1e-8)*n)
            # Shared Q/K projection routes relation coordinates into each head.
            route=torch.zeros(48,48)
            for h in range(4):
                for j in range(min(k,12)):route[h*12+j]=basis[j]
            for layer in m.layers:
                w=layer.self_attn.in_proj_weight
                mix(w[96:144],proj)
                old=layer.linear1.weight[:k].clone()
                layer.linear1.weight[:k].copy_(basis*old.norm(dim=1,keepdim=True))
                if mode in ['qk','qkv','qkvo']:
                    mix(w[:48],route);mix(w[48:96],route)
                if mode in ['qkv','qkvo']:
                    # Match value transport to the same per-head coordinates.
                    mix(w[96:144],route)
                if mode=='qkvo':mix(layer.self_attn.out_proj.weight,route.T)
            h=m(inputs(rows),True)[-1][:,-1];h=torch.cat([h,torch.ones(len(h),1)],1)
            y=F.one_hot(targets(rows),128).float()*4
            w=torch.linalg.solve(h.T@h+.1*torch.eye(h.shape[1]),h.T@y)
            m.head.weight.copy_(w[:-1].T);m.head.bias.copy_(w[-1])
    prep=time.perf_counter()-start
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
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
    hits={};streak={};train_time=0.;initial=None
    for step in range(a.steps+1):
        if step:
            t=time.perf_counter();b=rows[torch.randint(len(rows),(32,),generator=gen)]
            loss=F.cross_entropy(m(inputs(b))[:,-1],targets(b))
            opt.zero_grad();loss.backward();opt.step();train_time+=time.perf_counter()-t
        if step%5 and step!=a.steps:continue
        with torch.no_grad():
            tr=acc(rows);te=acc(test);an=analogy()
            loss=float(F.cross_entropy(m(inputs(test))[:,-1],targets(test)))
        if step==0:initial=dict(train=tr,test=te,analogy=an,test_loss=loss)
        for key,ok in [('train95',tr>=.95),('prediction',tr>=.99 and te==1),('joint',tr>=.99 and te==1 and an>=.8)]:
            streak[key]=streak.get(key,0)+1 if ok else 0
            if streak[key]>=3 and key not in hits:hits[key]=dict(step=step,tokens=step*64,compute_seconds=prep+train_time,wall_seconds=time.perf_counter()-start)
        row=dict(seed=seed,mode=mode,step=step,train=tr,test=te,analogy=an,test_loss=loss,initial=initial,prep_seconds=prep,train_seconds=train_time,wall_seconds=time.perf_counter()-start,hits=hits.copy())
        with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True);return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000);p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=30);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--modes',default='random,full,qk,qkv,qkvo,svd_full,shuffled_full')
    p.add_argument('--output',default='e14_3.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads);open(a.output,'w').close()
    modes=a.modes.split(',');rs=[]
    for i,s in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for m in modes[i%len(modes):]+modes[:i%len(modes)]:rs.append(run(s,m,a))
    for m in modes:
        r=[v for v in rs if v['mode']==m]
        print('SUMMARY',m,'initial', {k:statistics.mean(v['initial'][k] for v in r) for k in r[0]['initial']},'test',statistics.mean(v['test'] for v in r),'analogy',statistics.mean(v['analogy'] for v in r),'prep',statistics.mean(v['prep_seconds'] for v in r),flush=True)
        for key in ['train95','prediction','joint']:
            h=[v['hits'][key] for v in r if key in v['hits']]
            print(key,'reached',len(h),'/',len(r),'mean_steps',statistics.mean(v['step'] for v in h) if h else None,'mean_compute_seconds',statistics.mean(v['compute_seconds'] for v in h) if h else None,'mean_wall_seconds',statistics.mean(v['wall_seconds'] for v in h) if h else None,flush=True)
