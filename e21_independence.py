import argparse, time, json, math, copy
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM, corpus, batch, evaluate

@torch.no_grad()
def compress(base, trained, fraction, method, seed):
    out=copy.deepcopy(trained)
    total=kept=0
    g=torch.Generator().manual_seed(seed)
    for (name,w),(_,w0),(_,dst) in zip(trained.named_parameters(),base.named_parameters(),out.named_parameters()):
        total+=w.numel()
        if w.ndim!=2:
            kept+=w.numel()
            continue
        delta=w-w0
        if method=='weight_svd':delta=w
        if method in ('delta_svd','weight_svd'):
            u,s,v=torch.linalg.svd(delta,full_matrices=False)
            k=min(len(s),int(fraction*w.numel()/(w.shape[0]+w.shape[1]+1)))
            approx=(u[:,:k]*s[:k])@v[:k]
            kept+=k*(w.shape[0]+w.shape[1]+1)
        else:
            k=int(fraction*w.numel())
            flat=delta.flatten()
            ids=flat.abs().topk(k).indices if method=='magnitude' else torch.randperm(flat.numel(),generator=g)[:k]
            approx=torch.zeros_like(flat);approx[ids]=flat[ids];approx=approx.reshape_as(w)
            kept+=k
        dst.copy_(approx if method=='weight_svd' else w0+approx)
    return out,kept/total

@torch.no_grad()
def spectrum(base,m):
    result={}
    for (name,w),(_,w0) in zip(m.named_parameters(),base.named_parameters()):
        if w.ndim!=2:continue
        s=torch.linalg.svdvals(w-w0).square()
        p=s/s.sum().clamp_min(1e-30)
        result[name]={'effective_rank':float(torch.exp(-(p*p.clamp_min(1e-30).log()).sum())),
                      'rank90':int(torch.searchsorted(p.cumsum(0),torch.tensor(.9)))+1 if s.sum()>0 else 0,
                      'shape':list(w.shape)}
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',default='alice.txt');p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3);p.add_argument('--seed-start',type=int,default=90)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--context',type=int,default=32)
    p.add_argument('--batch',type=int,default=32);p.add_argument('--output',default='e21.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    (train,val,test),v,digest=corpus(a.text)
    # Warm up optimizer and kernels before timed runs.
    warm=LM(v,t=a.context);opt=torch.optim.AdamW(warm.parameters(),lr=.002)
    x,y=batch(train,torch.arange(a.batch),a.context)
    F.cross_entropy(warm(x).flatten(0,1),y.flatten()).backward();opt.step()
    del warm,opt
    Path(a.output).write_text('')
    def emit(r):
        print(json.dumps(r),flush=True)
        with open(a.output,'a') as f:f.write(json.dumps(r)+'\n')
    emit(dict(kind='data',digest=digest,vocab=v,sizes=[len(train),len(val),len(test)]))
    for seed in range(a.seed_start,a.seed_start+a.seeds):
        torch.manual_seed(seed+100);m=LM(v,t=a.context);base=copy.deepcopy(m)
        opt=torch.optim.AdamW(m.parameters(),lr=.002);g=torch.Generator().manual_seed(seed+200)
        elapsed=0
        for step in range(1,a.steps+1):
            t=time.perf_counter()
            x,y=batch(train,torch.randint(len(train)-a.context,(a.batch,),generator=g),a.context)
            loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
            opt.zero_grad();loss.backward();opt.step();elapsed+=time.perf_counter()-t
            if step not in (20,100,300,1000) and step!=a.steps:continue
            ref=evaluate(m,val,a.context)
            emit(dict(kind='reference',seed=seed,step=step,train_seconds=elapsed,validation=ref,spectrum=spectrum(base,m)))
            for method in ('delta_svd','weight_svd','magnitude','random'):
                for fraction in (.5,.2,.1,.02):
                    t=time.perf_counter();c,actual=compress(base,m,fraction,method,seed+step)
                    cost=time.perf_counter()-t
                    metrics=evaluate(c,val,a.context)
                    emit(dict(kind='reconstruction',seed=seed,step=step,method=method,requested=fraction,actual_scalar_fraction=actual,compression_seconds=cost,validation=metrics,delta_nll=metrics['nll']-ref['nll']))
            # Fixed final checkpoint and predeclared 10% delta-SVD only on independent test.
            if step==a.steps:
                c,actual=compress(base,m,.1,'delta_svd',seed+step)
                emit(dict(kind='final_test',seed=seed,reference=evaluate(m,test,a.context),reconstructed=evaluate(c,test,a.context),actual_scalar_fraction=actual))
if __name__=='__main__':main()
