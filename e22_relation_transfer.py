"""E22 preregistered: train-only relation transfer and compiler controls.
No pretrained weights, no validation/test fitting. Separate book from E21.
Primary diagnostic: masked whole-context NLL vs additive ridge.
Primary neural outcome: time to fixed NLL 1.90, with 2.50 diagnostic.
No speedup claim unless both methods reach threshold and test is comparable.
"""
import argparse, json, time, math, urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM, corpus, batch, evaluate, acquire

def counts(data,v):
    return torch.bincount((data[:-2]*v+data[1:-1])*v+data[2:],minlength=v**3).reshape(v*v,v).double()

def tables(c,v,fit,seed):
    # All conditional statistics exclude the targets of masked contexts.
    cf=c.clone();cf[~fit]=0
    back=cf.reshape(v,v,v).sum(0)+.1
    back/=back.sum(1,keepdim=True)
    a=torch.arange(v).repeat_interleave(v);b=torch.arange(v).repeat(v)
    prior=back[b]
    n=cf.sum(1)
    smooth=(cf+10*prior)/(n[:,None]+10)
    # Shared context geometry acquired only from retained rows.
    u,s,_=torch.linalg.svd(back.sqrt(),full_matrices=False)
    z=u[:,:8]*s[:8]
    z=z/z.square().mean().sqrt().clamp_min(1e-9)
    add=torch.cat([torch.ones(v*v,1,dtype=torch.double),
                   F.one_hot(a,v).double(),F.one_hot(b,v).double()],1)
    pair=(z[a,:,None]*z[b,None,:]).flatten(1)
    sh=z[torch.randperm(v,generator=torch.Generator().manual_seed(seed))]
    shuffled=(sh[a,:,None]*sh[b,None,:]).flatten(1)
    target=smooth.log()-prior.log()
    w=n.sqrt()
    def predict(x):
        xw=x*w[:,None]
        beta=torch.linalg.solve(xw.T@xw+10*torch.eye(x.shape[1],dtype=x.dtype),
                                xw.T@(target*w[:,None]))
        return (prior.log()+x@beta).softmax(1)
    return {'backoff':prior,'direct':smooth,'additive':predict(add),
            'relational':predict(torch.cat([add,pair],1)),
            'shuffled':predict(torch.cat([add,shuffled],1))},back

def score(c,p):
    return float(-(c*p.clamp_min(1e-30).log()).sum()/c.sum())

@torch.no_grad()
def compile_head(m,train,v,a,seed,kind):
    c=counts(train,v)
    ts,back=tables(c,v,torch.ones(v*v,dtype=torch.bool),seed)
    teacher=ts[kind].float();back=back.float()
    g=torch.Generator().manual_seed(seed+600)
    starts=torch.randperm(len(train)-a.context,generator=g)[:a.compile_windows]
    gram=torch.zeros(65,65);rhs=torch.zeros(65,v)
    for ids in starts.split(32):
        x,_=batch(train,ids,a.context)
        target=back[x].clone()
        target[:,1:]=teacher[x[:,:-1]*v+x[:,1:]]
        h=m(x,True).reshape(-1,64)
        h=torch.cat([h,torch.ones(len(h),1)],1)
        gram+=h.T@h;rhs+=h.T@target.reshape(-1,v).clamp_min(1e-30).log()
    w=torch.linalg.solve(gram+.1*torch.eye(65),rhs)
    m.head.weight.copy_(w[:-1].T);m.head.bias.copy_(w[-1])

def ngram_eval(ts,back,data,v,t):
    # Same non-overlapping windows and first-position context as neural evaluation.
    total={k:0. for k in ts};n=0
    for ids in torch.arange(0,len(data)-t,t).split(64):
        x,y=batch(data,ids,t)
        for k,p in ts.items():
            q=back[x[:,0],y[:,0]].log().sum()+p[x[:,:-1]*v+x[:,1:],y[:,1:]].clamp_min(1e-30).log().sum()
            total[k]-=float(q)
        n+=y.numel()
    return {k:val/n for k,val in total.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',default='looking_glass_e22.txt')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=100)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--compile-windows',type=int,default=256)
    p.add_argument('--output',default='results/E22.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    start=time.perf_counter()
    path=Path(a.text)
    if not path.exists():
        req=urllib.request.Request('https://www.gutenberg.org/cache/epub/12/pg12.txt',headers={'User-Agent':'CON research benchmark'})
        path.write_bytes(urllib.request.urlopen(req,timeout=60).read())
    (train,val,test),v,digest=corpus(a.text)
    assert digest!='7827346590738105ce9a3b14a0ba32ec7f4e6bd3290f2b2127e0de64abcd2644'
    data_seconds=time.perf_counter()-start
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text('')
    def emit(r):
        line=json.dumps(r,allow_nan=False);print(line,flush=True)
        with open(a.output,'a') as f:f.write(line+'\n')
    emit(dict(kind='data',digest=digest,vocab=v,sizes=[len(train),len(val),len(test)],data_seconds=data_seconds,config=vars(a),torch=torch.__version__,targets=[2.5,1.9],source='Gutenberg 12'))
    # Warm common PyTorch operations before timers.
    warm=LM(v,t=a.context);opt=torch.optim.AdamW(warm.parameters(),lr=.002)
    x,y=batch(train,torch.arange(a.batch),a.context)
    F.cross_entropy(warm(x).flatten(0,1),y.flatten()).backward();opt.step()
    evaluate(warm,val,a.context);del warm,opt
    c=counts(train,v)
    eligible=torch.where(c.sum(1)>=20)[0]
    assert len(eligible)>=10
    for seed in range(a.seed_start,a.seed_start+a.seeds):
        # Predeclared masked context split. No target counts from held rows in features or fit.
        held=eligible[torch.randperm(len(eligible),generator=torch.Generator().manual_seed(seed+500))[:len(eligible)//5]]
        fit=torch.ones(v*v,dtype=torch.bool);fit[held]=False
        t=time.perf_counter();ts,_=tables(c,v,fit,seed)
        emit(dict(kind='closure',seed=seed,held_contexts=len(held),held_tokens=int(c[held].sum()),fit_contexts=int(((c.sum(1)>0)&fit).sum()),seconds=time.perf_counter()-t,nll={k:score(c[held],p[held]) for k,p in ts.items()}))
        t=time.perf_counter();ts,back=tables(counts(train,v),v,torch.ones(v*v,dtype=torch.bool),seed)
        prep=time.perf_counter()-t
        emit(dict(kind='ngram',seed=seed,prep=prep,validation=ngram_eval(ts,back,val,v,a.context),test=ngram_eval(ts,back,test,v,a.context)))
        modes=['random','e20','direct','relational']
        shift=(seed-a.seed_start)%len(modes)
        for mode in modes[shift:]+modes[:shift]:
            torch.manual_seed(seed+100)
            t0=time.perf_counter();m=LM(v,t=a.context)
            if mode=='e20':acquire(m,train,v,a,'compiler',seed)
            elif mode!='random':compile_head(m,train,v,a,seed,mode)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            prep=time.perf_counter()-t0
            g=torch.Generator().manual_seed(seed+200)
            compute=prep;validation_seconds=0.;hits={}
            for step in range(a.steps+1):
                if step:
                    t=time.perf_counter()
                    x,y=batch(train,torch.randint(len(train)-a.context,(a.batch,),generator=g),a.context)
                    loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
                    opt.zero_grad();loss.backward();opt.step()
                    compute+=time.perf_counter()-t
                if step not in (0,1,2,5,10,20) and step%50 and step!=a.steps:continue
                t=time.perf_counter();metrics=evaluate(m,val,a.context)
                validation_seconds+=time.perf_counter()-t
                emit(dict(kind='checkpoint',seed=seed,mode=mode,step=step,compute=compute,validation_seconds=validation_seconds,validation=metrics))
                for target in (2.5,1.9):
                    if metrics['nll']<=target and str(target) not in hits:
                        # Frozen checkpoint, test not used for decisions.
                        hits[str(target)]=dict(step=step,compute=compute,with_validation=compute+validation_seconds,test=evaluate(m,test,a.context))
            emit(dict(kind='final_test',seed=seed,mode=mode,params=sum(p.numel() for p in m.parameters()),prep=prep,compute=compute,validation_seconds=validation_seconds,hits=hits,test=evaluate(m,test,a.context)))
if __name__=='__main__':main()
