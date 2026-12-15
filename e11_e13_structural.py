import argparse,random,time,json,statistics
import torch
from torch import nn
import torch.nn.functional as F
from e10_dimensionality import Model

def run(seed,a):
    rng=random.Random(seed)
    ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    # Same observations for every method. No latent attributes supplied.
    rows=torch.tensor([[ids[i],c,(i>>(c%5))&1] for i in range(32) for c in range(32) if not(i in held and c==0)])
    test=torch.tensor([[ids[i],0,i&1] for i in sorted(held)])
    def analogy(z):
        correct=total=0
        for j in range(5):
            pairs=[(i,i|(1<<j)) for i in range(32) if not(i>>j&1)]
            ref=[z[ids[v]]-z[ids[u]] for u,v in pairs if u not in held and v not in held]
            if not ref:continue
            off=torch.stack(ref).mean(0)
            for u,v in pairs:
                if (u in held)==(v in held):continue
                src,dst,sign=(u,v,1) if v in held else (v,u,-1)
                d=torch.linalg.vector_norm(z-(z[ids[src]]+sign*off),dim=1)
                d[ids[src]]=float('inf')
                correct+=int(d.argmin()==ids[dst]);total+=1
        return correct/max(total,1)
    def report(mode,pred,z,t,**kw):
        result=dict(seed=seed,mode=mode,test=float((pred==test[:,2]).float().mean()),analogy=analogy(z),seconds=t,**kw)
        print(json.dumps(result),flush=True);return result
    results=[]
    for mode in ['nearest_context','svd','con_columns']:
        start=time.perf_counter()
        x=torch.full((32,32),float('nan'))
        x[rows[:,0],rows[:,1]]=rows[:,2].float()
        # Discover equivalent or complementary columns from observed overlap.
        # Require at least 8 overlapping observations; no test labels used.
        if mode=='con_columns':
            groups=[]; reps=[]
            for c in range(32):
                found=False
                for g,r in enumerate(reps):
                    mask=x[:,c].isfinite() & r.isfinite()
                    if int(mask.sum())<8:continue
                    eq=bool((x[mask,c]==r[mask]).all())
                    inv=bool((x[mask,c]==1-r[mask]).all())
                    if eq or inv:
                        v=1-x[:,c] if inv else x[:,c]
                        reps[g]=torch.where(r.isfinite(),r,v)
                        groups[g].append((c,inv));found=True;break
                if not found:reps.append(x[:,c].clone());groups.append([(c,False)])
            filled=x.clone()
            for g,r in zip(groups,reps):
                for c,inv in g:
                    v=1-r if inv else r
                    filled[:,c]=torch.where(x[:,c].isfinite(),x[:,c],v)
            z=torch.nan_to_num(torch.stack(reps,dim=1),nan=.5)
            pred=torch.nan_to_num(filled[test[:,0],0],nan=.5).round().long()
            results.append(report(mode,pred,z,time.perf_counter()-start,dimensions=z.shape[1]))
        elif mode=='nearest_context':
            known=x[:,0].isfinite()
            candidates=x[:,1:]
            err=torch.minimum((candidates[known]-x[known,0,None]).abs().mean(0),(1-candidates[known]-x[known,0,None]).abs().mean(0))
            c=int(err.argmin())+1
            flip=bool((x[known,c]!=x[known,0]).float().mean()>.5)
            pred=(1-x[test[:,0],c] if flip else x[test[:,0],c]).long()
            z=torch.nan_to_num(x,nan=.5)
            results.append(report(mode,pred,z,time.perf_counter()-start,dimensions=32))
        else:
            # Iterative low-rank matrix completion; rank selected by
            # observed-only validation, never by latent property count.
            observed=x.isfinite()
            vg=torch.Generator().manual_seed(seed+500)
            loc=observed.nonzero(); val=loc[torch.randperm(len(loc),generator=vg)[:100]]
            fit=observed.clone();fit[val[:,0],val[:,1]]=False
            def complete(mask,k):
                y=torch.where(mask,x,torch.full_like(x,.5))
                for _ in range(20):
                    u,s,v=torch.linalg.svd(y,full_matrices=False)
                    rec=(u[:,:k]*s[:k])@v[:k]
                    y=torch.where(mask,x,rec.clamp(0,1))
                return y
            scores=[]
            for k in [1,2,4,8,16,32]:
                y=complete(fit,k)
                scores.append((float((y[val[:,0],val[:,1]]-x[val[:,0],val[:,1]]).square().mean()),k))
            k=min(scores)[1];y=complete(observed,k)
            u,s,v=torch.linalg.svd(y-y.mean(0),full_matrices=False)
            z=u[:,:k]*s[:k]
            results.append(report(mode,y[test[:,0],0].round().long(),z,time.perf_counter()-start,dimensions=k))
    for mode in ['transformer','confidence_skip','con_skip','random_skip']:
        start=time.perf_counter()
        torch.manual_seed(seed+100);m=Model(2)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        gen=torch.Generator().manual_seed(seed+200)
        rg=random.Random(seed+900)
        # Online discovery using only examples already presented.
        seen=torch.full((32,32),-1,dtype=torch.long)
        updates=0;processed=0;skipped=0;hits=None
        for step in range(a.steps):
            b=rows[torch.randint(len(rows),(32,),generator=gen)]
            inp=torch.stack([b[:,0],32+b[:,1]],1);target=64+2*b[:,1]+b[:,2]
            keep=torch.ones(len(b),dtype=torch.bool)
            if mode=='con_skip':
                # Equivalent context relations certified on prior observations.
                for j,(i,c,y) in enumerate(b.tolist()):
                    if seen[i,c]>=0:continue
                    for d in range(32):
                        if d==c or seen[i,d]<0:continue
                        mask=(seen[:,c]>=0)&(seen[:,d]>=0)
                        if int(mask.sum())<8:continue
                        eq=bool((seen[mask,c]==seen[mask,d]).all())
                        inv=bool((seen[mask,c]!=seen[mask,d]).all())
                        if (eq and int(seen[i,d])==y) or (inv and 1-int(seen[i,d])==y):
                            keep[j]=False;break
                # Preserve exact repeats for optimization; skip only inferred new cells.
                seen[b[:,0],b[:,1]]=b[:,2]
            elif mode=='confidence_skip':
                with torch.no_grad():
                    p=m(inp)[:,-1].softmax(-1).gather(1,target[:,None]).squeeze(1)
                    keep=p<.99
            elif mode=='random_skip':
                keep=torch.tensor([rg.random()>=.5 for _ in range(len(b))])
            processed+=len(b);skipped+=int((~keep).sum())
            if keep.any():
                loss=F.cross_entropy(m(inp[keep])[:,-1],target[keep])
                opt.zero_grad();loss.backward();opt.step();updates+=1
            if (step+1)%100==0:
                with torch.no_grad():
                    ti=torch.stack([test[:,0],32+test[:,1]],1)
                    pred=m(ti)[:,-1].argmax(-1)
                    acc=float((pred==64+2*test[:,1]+test[:,2]).float().mean())
                    if acc==1 and hits is None:hits=step+1
        with torch.no_grad():
            ti=torch.stack([test[:,0],32+test[:,1]],1)
            pred=m(ti)[:,-1].argmax(-1)-64-2*test[:,1]
            z=m(torch.arange(32).view(-1,1),True)[-1][:,0]
        results.append(report(mode,pred,z,time.perf_counter()-start,updates=updates,processed=processed,skipped=skipped,first_test100=hits))
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e11_e13.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    allrows=[]
    for s in range(a.seeds):
        allrows.extend(run(s,a))
    with open(a.output,'w') as f:
        for r in allrows:f.write(json.dumps(r)+'\n')
    for mode in dict.fromkeys(r['mode'] for r in allrows):
        rs=[r for r in allrows if r['mode']==mode]
        print('SUMMARY',mode,json.dumps({k:statistics.mean(r[k] for r in rs) for k in ['test','analogy','seconds']+(['updates','processed','skipped'] if 'updates' in rs[0] else ['dimensions'])}),flush=True)
