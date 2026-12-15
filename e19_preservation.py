import argparse,random,time,json,statistics
import torch
import torch.nn.functional as F
from e10_dimensionality import Model

def run(seed,mode,a):
    variant=a.variant
    rng=random.Random(seed);ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    rows=torch.tensor([[ids[i],c,(i>>(c%5))&1] for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([[ids[i],0,i&1] for i in sorted(held)])
    # Independent validation cells excluded from all acquisition and fitting.
    vg=torch.Generator().manual_seed(seed+901)
    candidates=torch.where(rows[:,1]!=0)[0]
    masked=candidates[torch.randperm(len(candidates),generator=vg)[:128]]
    keep=torch.ones(len(rows),dtype=torch.bool);keep[masked]=False
    validation=rows[masked].clone();rows=rows[keep]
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
            if variant in ('compiler','calibrated','preserve'):
                # Construct class separators from acquired relation coordinates.
                # Use observed hidden states only; no missing pair is evaluated here.
                features=h[:,:-1]
                center=features.mean(0)
                # Shared covariance whitening, not a fit to answer-token targets.
                cov=(features-center).T@(features-center)/len(features)
                metric=torch.linalg.solve(cov+.1*torch.eye(features.shape[1]),torch.eye(features.shape[1]))
                weights=[];biases=[]
                for c,(j,sign) in enumerate(mapping):
                    sel=rows[:,1]==c
                    f=features[sel]
                    # Partition observed features by acquired structural coordinate.
                    bits=reps[j][rows[sel,0]]
                    if sign==-1:bits=1-bits
                    if not ((bits==0).any() and (bits==1).any()):raise RuntimeError('Incomplete relation')
                    for bit in (0,1):
                        mu=f[bits==bit].mean(0)
                        ww=metric@mu
                        weights.append(ww);biases.append(-.5*mu@ww)
                ww=torch.stack(weights);bb=torch.stack(biases)
                # Preserve output scale of the original Full initialization.
                scale=m.head.weight[64:128].norm()/ww.norm().clamp_min(1e-8)
                m.head.weight[64:128].copy_(ww*scale)
                m.head.bias[64:128].copy_(bb*scale)
            if variant in ('calibrated','preserve'):
                # Fixed scale, chosen before evaluation; no test-based tuning.
                m.head.weight.mul_(4);m.head.bias.mul_(4)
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
            logits=m(inputs(b))[:,-1];target=targets(b)
            if variant=='preserve':
                wrong=logits.detach().argmax(-1)!=target
                # Preserve correct training predictions: update only the head,
                # and reject updates that break any previously correct training row.
                if wrong.any():
                    with torch.no_grad():
                        before=m(inputs(rows))[:,-1].argmax(-1)==targets(rows)
                        oldw=m.head.weight.clone();oldb=m.head.bias.clone()
                    loss=F.cross_entropy(logits[wrong],target[wrong])
                    opt.zero_grad();loss.backward()
                    for name,param in m.named_parameters():
                        if not name.startswith('head.'):param.grad=None
                    # Stateless SGD permits exact rollback.
                    with torch.no_grad():
                        for param in m.head.parameters():
                            if param.grad is not None:param.add_(param.grad,alpha=-.002)
                        after=m(inputs(rows))[:,-1].argmax(-1)==targets(rows)
                        if (before & ~after).any():
                            m.head.weight.copy_(oldw);m.head.bias.copy_(oldb)
            else:
                loss=F.cross_entropy(logits,target)
                opt.zero_grad();loss.backward();opt.step()
            train_time+=time.perf_counter()-t
        if step%5 and step!=a.steps:continue
        with torch.no_grad():
            tr=acc(rows);te=acc(validation);an=analogy()
            loss=float(F.cross_entropy(m(inputs(validation))[:,-1],targets(validation)))
        if step==0:initial=dict(train=tr,test=te,analogy=an,test_loss=loss)
        if step==0 and tr>=.99 and te==1 and an>=.8:
            hits['zero_step']=dict(step=0,compute_seconds=prep,wall_seconds=time.perf_counter()-start)
        for key,ok in [('train95',tr>=.95),('prediction',tr>=.99 and te==1),('joint',tr>=.99 and te==1 and an>=.8)]:
            streak[key]=streak.get(key,0)+1 if ok else 0
            if streak[key]>=3 and key not in hits:hits[key]=dict(step=step,tokens=step*64,compute_seconds=prep+train_time,wall_seconds=time.perf_counter()-start)
        row=dict(variant=variant,seed=seed,mode=mode,step=step,train=tr,test=te,analogy=an,test_loss=loss,initial=initial,prep_seconds=prep,train_seconds=train_time,wall_seconds=time.perf_counter()-start,hits=hits.copy())
        with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    with torch.no_grad():row['independent_test']=acc(test)
    print(json.dumps(row),flush=True);return row



if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=70)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e19.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads);open(a.output,'w').close()
    configs=[('random','baseline'),('full','baseline'),('full','compiler'),('full','calibrated'),('full','preserve')]
    results={}
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode,variant in configs[i%len(configs):]+configs[:i%len(configs)]:
            a.variant=variant;results[seed,mode,variant]=run(seed,mode,a)
    for mode,variant in configs:
        rs=[results[s,mode,variant] for s in range(a.seed_start,a.seed_start+a.seeds)]
        print('SUMMARY',mode,variant,'initial',{k:statistics.mean(r['initial'][k] for r in rs) for k in rs[0]['initial']},'independent_test',statistics.mean(r['independent_test'] for r in rs),'final_validation',statistics.mean(r['test'] for r in rs),'analogy',statistics.mean(r['analogy'] for r in rs),flush=True)
        for key in ['zero_step','prediction','joint']:
            hs=[r['hits'][key] for r in rs if key in r['hits']]
            print(key,'reached',len(hs),'/',len(rs),'steps',statistics.mean(h['step'] for h in hs) if hs else None,'compute',statistics.mean(h['compute_seconds'] for h in hs) if hs else None,flush=True)
    for _,variant in configs[2:]:
        pairs=[(results[s,'full','baseline'],results[s,'full',variant]) for s in range(a.seed_start,a.seed_start+a.seeds)]
        ok=all('joint' in b['hits'] and 'joint' in c['hits'] and c['independent_test']>=b['independent_test'] and c['analogy']>=b['analogy'] for b,c in pairs)
        if ok:
            bt=[b['hits']['joint']['compute_seconds'] for b,c in pairs];ct=[c['hits']['joint']['compute_seconds'] for b,c in pairs]
            print('PAIRED',variant,'speedup',sum(bt)/sum(ct),'wins',sum(c<b for b,c in zip(bt,ct)),flush=True)
            ok=sum(ct)<=.95*sum(bt) and sum(c<b for b,c in zip(bt,ct))>=.8*len(bt)
        print('PROMOTION',variant,'candidate' if ok else 'retain_full_baseline',flush=True)
