"""E28: bounded out-of-fold calibration of prior strength by context support.
Primary val NLL 4.5, secondary 4.0; paired test at hit and final <= comparator+.02.
Calibrate five fixed support bins using 1024 tokens per training fold, no val/test.
Compare strong E27 half/cross-adaptive, ordinary adaptive, random/zero head.
Report calibration and full wall plus retained and peak prior buffer bytes.
"""
import argparse, copy, hashlib, json, re, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM,batch,evaluate
from e23_residual_prior import ResidualLM

BOOKS={'train':[84,1342,1661],'val':[1260],'test':[2591]}
TOKEN=re.compile(r'\s*\w+|\s*[^\w\s]|\s+',re.UNICODE)

def get_book(book,limit):
    path=Path('e28_pg'+str(book)+'.txt')
    if not path.exists():
        req=urllib.request.Request(f'https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt',headers={'User-Agent':'CON research benchmark'})
        path.write_bytes(urllib.request.urlopen(req,timeout=40).read())
    raw=path.read_text(encoding='utf-8-sig')
    start=re.search(r'\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*',raw,re.I)
    end=re.search(r'\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK',raw,re.I)
    assert start and end and end.start()>start.end(), book
    raw=re.sub(r'\s+',' ',raw[start.end():end.start()]).strip()
    assert len(raw)>=limit,book
    return raw[:limit]

def merge_pair(seq,pair,newid):
    out=[];i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(newid);i+=2
        else:out.append(seq[i]);i+=1
    return tuple(out)

def load_data(a):
    texts={s:[get_book(k,a.train_chars if s=='train' else a.eval_chars) for k in ids] for s,ids in BOOKS.items()}
    digests={s:[hashlib.sha256(t.encode()).hexdigest() for t in ts] for s,ts in texts.items()}
    assert len({d for group in digests.values() for d in group})==5
    words=Counter(tuple(p.encode()) for t in texts['train'] for p in TOKEN.findall(t))
    merges=[];expansions={i:bytes([i]) for i in range(256)}
    for i in range(a.pieces):
        pairs=Counter()
        for w,n in words.items():
            for pair in zip(w,w[1:]):pairs[pair]+=n
        if not pairs:break
        pair=min(pairs,key=lambda k:(-pairs[k],k))
        if pairs[pair]<2:break
        newid=257+i;merges.append(pair)
        expansions[newid]=expansions[pair[0]]+expansions[pair[1]]
        nxt=Counter()
        for w,n in words.items():nxt[merge_pair(w,pair,newid)]+=n
        words=nxt
    v=257+len(merges)
    ranks={p:i for i,p in enumerate(merges)}
    cache={}
    def encode_piece(piece):
        if piece not in cache:
            seq=tuple(piece.encode())
            while len(seq)>1:
                rank=min((ranks.get(p,len(merges)) for p in zip(seq,seq[1:])),default=len(merges))
                if rank==len(merges):break
                seq=merge_pair(seq,merges[rank],257+rank)
            cache[piece]=seq
        return cache[piece]
    encoded={};fallback={}
    for split,ts in texts.items():
        seq=[];nbyte=0
        for j,t in enumerate(ts):
            if j:seq.append(256)
            ids=[k for p in TOKEN.findall(t) for k in encode_piece(p)]
            assert b''.join(expansions[k] for k in ids)==t.encode()
            seq.extend(ids);nbyte+=sum(k<256 for k in ids)
        encoded[split]=torch.tensor(seq,dtype=torch.long)
        fallback[split]=nbyte/len(seq)
    source=encoded['train'].tolist()
    grams=set(zip(*(source[i:] for i in range(16))))
    overlap={}
    for split in ('val','test'):
        x=encoded[split].tolist()
        overlap[split]=sum(g in grams for g in zip(*(x[i:] for i in range(16))))/max(1,len(x)-15)
    merge_hash=hashlib.sha256(json.dumps(merges,separators=(',',':')).encode()).hexdigest()
    return encoded,v,dict(digests=digests,books=BOOKS,fallback_fraction=fallback,overlap16=overlap,sizes={s:len(x) for s,x in encoded.items()},tokenizer_merges=len(merges),tokenizer_bytes=8*len(merges),tokenizer_hash=merge_hash)

class SparsePrior(torch.nn.Module):
    def __init__(self,train,v,order,cap=16):
        super().__init__();self.v=v;self.order=order
        count=torch.bincount(train,minlength=v).float()+.1
        self.register_buffer('unigram',count/count.sum())
        seq=train.tolist()
        for h in range(1,order):
            co=defaultdict(Counter)
            if h==1:
                for x,y in zip(seq,seq[1:]):co[x][y]+=1
            else:
                for x,z,y in zip(seq,seq[1:],seq[2:]):co[x*v+z][y]+=1
            keys=sorted(k for k,c in co.items() if sum(c.values())>=3)
            ids=torch.zeros(len(keys),cap,dtype=torch.long)
            values=torch.zeros(len(keys),cap)
            for i,k in enumerate(keys):
                top=sorted(co[k].items(),key=lambda x:(-x[1],x[0]))[:cap]
                ids[i,:len(top)]=torch.tensor([t for t,n in top])
                values[i,:len(top)]=torch.tensor([n for t,n in top],dtype=torch.float)
            self.register_buffer('keys'+str(h),torch.tensor(keys,dtype=torch.long))
            self.register_buffer('ids'+str(h),ids)
            self.register_buffer('counts'+str(h),values)
    def update(self,p,key,h):
        keys=getattr(self,'keys'+str(h))
        if not keys.numel():return p
        ix=torch.searchsorted(keys,key.contiguous()).clamp_max(len(keys)-1)
        c=getattr(self,'counts'+str(h))[ix]*(keys[ix]==key).unsqueeze(-1)
        ids=getattr(self,'ids'+str(h))[ix]
        # Selected counts plus interpolated shorter-context probability.
        p=p.mul(10).scatter_add(-1,ids,c)
        return p/(10+c.sum(-1,keepdim=True))
    def forward(self,x):
        p=self.unigram.expand(*x.shape,self.v)
        if self.order>=2:p=self.update(p,x,1)
        if self.order>=3 and x.size(1)>1:
            p=torch.cat([p[:,:1],self.update(p[:,1:],x[:,:-1]*self.v+x[:,1:],2)],dim=1)
        return p.log()

def support_bins(prior,x):
    def support(key,h):
        keys=getattr(prior,'keys'+str(h))
        if not keys.numel():return torch.zeros_like(key)
        ix=torch.searchsorted(keys,key.contiguous()).clamp_max(len(keys)-1)
        return (getattr(prior,'counts'+str(h))[ix].sum(-1)*(keys[ix]==key)).long()
    count=support(x,1)
    if x.size(1)>1:
        count=torch.cat([count[:,:1],count[:,1:]+support(x[:,:-1]*prior.v+x[:,1:],2)],1)
    return torch.bucketize(count.contiguous(),torch.tensor([3,8,32,128]),right=True)

def retained_train(folds,excluded):
    kept=[]
    for j,part in enumerate(folds):
        if j!=excluded:
            if kept:kept.append(torch.tensor([256],dtype=torch.long))
            kept.append(part)
    return torch.cat(kept)

@torch.no_grad()
def calibrate(folds,v,context,full_bytes):
    grid=torch.tensor([0.,.25,.5,.75,1.])
    totals=torch.zeros(5,5,dtype=torch.double)
    counts=torch.zeros(5,dtype=torch.long)
    peak=full_bytes
    for j,fold in enumerate(folds):
        p=SparsePrior(retained_train(folds,j),v,3)
        peak=max(peak,full_bytes+memory_bytes(p))
        starts=torch.linspace(0,len(fold)-context-1,32).long()
        x,y=batch(fold,starts,context)
        u=p.unigram.log()
        delta=p(x)-u
        bins=support_bins(p,x).flatten()
        counts+=torch.bincount(bins,minlength=5)
        for i,alpha in enumerate(grid):
            loss=F.cross_entropy((u+alpha*delta).flatten(0,1),y.flatten(),reduction='none')
            totals[i].scatter_add_(0,bins,loss.double())
        del p
    # Fixed conservative default for rare calibration bins; no validation tuning.
    strengths=torch.where(counts>=32,grid[totals.argmin(0)],torch.full((5,),.5))
    return strengths,counts.tolist(),peak

class TemperedOnly(torch.nn.Module):
    def __init__(self,prior,alpha):
        super().__init__();self.prior=prior
        self.register_buffer('alpha',alpha)
    def forward(self,x):
        u=self.prior.unigram.log()
        strength=self.alpha[support_bins(self.prior,x)].unsqueeze(-1) if self.alpha.numel()>1 else self.alpha
        return u+strength*(self.prior(x)-u)

class PriorResidual(LM):
    def __init__(self,v,t,prior,mode,alpha=None):
        super().__init__(v,t=t);self.prior=prior;self.mode=mode
        if alpha is not None:self.register_buffer('alpha',alpha)
        with torch.no_grad():self.head.weight.zero_();self.head.bias.zero_()
        if mode=='adaptive':
            self.gate=torch.nn.Linear(64,1)
            with torch.no_grad():self.gate.weight.zero_();self.gate.bias.zero_()
    def forward(self,x,hidden=False):
        h=super().forward(x,True)
        if hidden:return h
        logits=self.head(h)
        p=self.prior(x)
        if self.mode in ('half','adaptive','calibrated'):
            u=self.prior.unigram.log()
            if self.mode=='calibrated':strength=self.alpha[support_bins(self.prior,x)].unsqueeze(-1)
            else:strength=.5 if self.mode=='half' else self.gate(h).sigmoid()
            p=u+strength*(p-u)
        return logits+p

def memory_bytes(m):
    return sum(x.numel()*x.element_size() for x in m.buffers())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=700)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--pieces',type=int,default=512)
    p.add_argument('--train-chars',type=int,default=100000)
    p.add_argument('--eval-chars',type=int,default=40000)
    p.add_argument('--output',default='results/E28.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    targets=(5.5,5.0,4.5,4.0,3.5)
    t=time.perf_counter();data,v,meta=load_data(a);data_seconds=time.perf_counter()-t
    train,val,test=[data[k] for k in ('train','val','test')]
    # Shared measured framework warmup, charged to every cold comparison.
    t=time.perf_counter();torch.manual_seed(0);warm=LM(v,t=a.context)
    opt=torch.optim.AdamW(warm.parameters(),lr=.002)
    x,y=batch(train,torch.arange(a.batch),a.context)
    F.cross_entropy(warm(x).flatten(0,1),y.flatten()).backward();opt.step()
    evaluate(warm,train[:2048],a.context)
    del warm,opt
    warm_seconds=time.perf_counter()-t;data_seconds+=warm_seconds;meta['warm_seconds']=warm_seconds
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text('')
    def emit(r):
        line=json.dumps(r,allow_nan=False);print(line,flush=True)
        with open(a.output,'a') as f:f.write(line+'\n')
    emit(dict(kind='data',config=vars(a),vocab=v,data_seconds=data_seconds,targets=targets,torch=torch.__version__,**meta))
    folds=list(train.tensor_split(4))
    assert min(len(f) for f in folds)>a.context+a.batch
    modes=['random','zero_head','unigram','half','adaptive','cross_adaptive','calibrated']
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            torch.manual_seed(seed+100);start=time.perf_counter();prior_bytes=0;fold_priors=[]
            base_mode=mode.removeprefix('cross_');alpha=None;calibration_counts=None;calibration_seconds=0.;calibration_peak=0
            if mode=='random':m=LM(v,t=a.context)
            elif mode=='zero_head':m=ResidualLM(v,a.context,torch.empty(0))
            else:
                prior=SparsePrior(train,v,{'unigram':1,'half':3,'adaptive':3,'calibrated':3}[base_mode])
                prior_bytes=memory_bytes(prior)
                if mode=='calibrated':
                    ts=time.perf_counter();alpha,calibration_counts,calibration_peak=calibrate(folds,v,a.context,prior_bytes)
                    calibration_seconds=time.perf_counter()-ts;prior_bytes+=alpha.numel()*alpha.element_size()
                m=PriorResidual(v,a.context,prior,base_mode,alpha)
                if mode.startswith('cross_'):
                    for f in range(4):
                        # Avoid artificial adjacency between retained folds via separator.
                        kept=[]
                        for j,part in enumerate(folds):
                            if j!=f:
                                if kept:kept.append(torch.tensor([256],dtype=torch.long))
                                kept.append(part)
                        fold_priors.append(SparsePrior(torch.cat(kept),v,3))
            training_prior_bytes=prior_bytes+sum(memory_bytes(p) for p in fold_priors)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+200)
            prep=time.perf_counter()-start;params=sum(p.numel() for p in m.parameters())
            update_seconds=0.;validation_seconds=0.;hits={};snapshots={}
            for step in range(a.steps+1):
                if step:
                    t=time.perf_counter()
                    f=int(torch.randint(4,(1,),generator=g))
                    part=folds[f]
                    x,y=batch(part,torch.randint(len(part)-a.context,(a.batch,),generator=g),a.context)
                    if fold_priors:m.prior=fold_priors[f]
                    loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
                    opt.zero_grad();loss.backward();opt.step()
                    if fold_priors:m.prior=prior
                    update_seconds+=time.perf_counter()-t
                if step not in (0,1,2,5,10,20,25) and step%50 and step!=a.steps:continue
                t=time.perf_counter();metrics=evaluate(m,val,a.context);validation_seconds+=time.perf_counter()-t
                for target in targets:
                    k=str(target)
                    if metrics['nll']<=target and k not in hits:
                        if step not in snapshots:snapshots[step]=copy.deepcopy(m.state_dict())
                        hits[k]=dict(step=step,tokens=step*a.batch*a.context,wall=time.perf_counter()-start,compute=prep+update_seconds,validation=metrics)
                emit(dict(kind='checkpoint',seed=seed,mode=mode,step=step,wall=time.perf_counter()-start,compute=prep+update_seconds,validation_seconds=validation_seconds,validation=metrics))
            gate_summary=None
            if base_mode=='adaptive':
                with torch.no_grad():
                    gs=[]
                    for ids in torch.arange(0,len(val)-a.context,a.context).split(64):
                        xx,_=batch(val,ids,a.context)
                        gs.append(m.gate(m(xx,True)).sigmoid().flatten())
                    z=torch.cat(gs)
                    gate_summary=dict(mean=float(z.mean()),min=float(z.min()),max=float(z.max()),std=float(z.std()))
            wall=time.perf_counter()-start;t=time.perf_counter();final=evaluate(m,test,a.context)
            for h in hits.values():
                m.load_state_dict(snapshots[h['step']]);h['test']=evaluate(m,test,a.context)
            test_seconds=time.perf_counter()-t
            emit(dict(kind='final_test',seed=seed,mode=mode,params=params,prior_bytes=prior_bytes,training_prior_bytes=training_prior_bytes,gate_validation=gate_summary,calibration_seconds=calibration_seconds,calibration_peak_prior_bytes=calibration_peak,calibration_strengths=alpha.tolist() if alpha is not None else None,calibration_counts=calibration_counts,prep=prep,compute=prep+update_seconds,validation_seconds=validation_seconds,wall=wall,full_wall=wall+test_seconds+data_seconds,test_seconds=test_seconds,steps=a.steps,tokens=a.steps*a.batch*a.context,hits=hits,test=final))
    for order,kind in enumerate(('unigram','bigram','trigram'),1):
        t=time.perf_counter();prior=SparsePrior(train,v,order);prep=time.perf_counter()-t
        validation=evaluate(prior,val,a.context);val_wall=time.perf_counter()-t
        test_metrics=evaluate(prior,test,a.context)
        emit(dict(kind='prior_only',mode=kind,params=0,prior_bytes=memory_bytes(prior),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics))

    for kind in ('half','calibrated'):
        t=time.perf_counter();prior=SparsePrior(train,v,3)
        if kind=='calibrated':alpha,counts,peak=calibrate(folds,v,a.context,memory_bytes(prior))
        else:alpha=torch.tensor([.5]);counts=None;peak=memory_bytes(prior)
        m=TemperedOnly(prior,alpha);prep=time.perf_counter()-t
        validation=evaluate(m,val,a.context);val_wall=time.perf_counter()-t
        test_metrics=evaluate(m,test,a.context)
        emit(dict(kind='prior_only',mode=kind,params=0,prior_bytes=memory_bytes(m),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics,calibration_strengths=alpha.tolist(),calibration_counts=counts,calibration_peak_prior_bytes=peak))

if __name__=='__main__':main()
