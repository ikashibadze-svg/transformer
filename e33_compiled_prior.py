"""E33: compile acquired prior into sparse additive log corrections.
Final bounded experiment. Fresh books. Predeclare paired quality against both
full neural baselines at 1000 updates: choose largest fixed validation threshold
<= min of their final validation NLL minus .10, without test data; require
candidate test NLL <= each baseline + .02 in every seed. Include acquisition,
validation, common data and individual deferred test time. No test tuning.
"""
import argparse, copy, hashlib, json, re, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM,batch,evaluate
from e23_residual_prior import ResidualLM

BOOKS={'train':[84,1342,1661],'val':[11],'test':[174]}
TOKEN=re.compile(r'\s*\w+|\s*[^\w\s]|\s+',re.UNICODE)

def get_book(book,limit):
    path=Path('e33_pg'+str(book)+'.txt')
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

class PackedPrior(SparsePrior):
    """Exact unpadded storage of the same selected counts as SparsePrior."""
    def __init__(self,train,v,order,cap=16):
        torch.nn.Module.__init__(self)
        self.v=v;self.order=order;self.cap=cap
        assert v*v < 2**31 and v <= 32768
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
            offsets=[0];ids=[];values=[]
            for k in keys:
                top=sorted(co[k].items(),key=lambda x:(-x[1],x[0]))[:cap]
                ids.extend(t for t,n in top);values.extend(n for t,n in top)
                offsets.append(len(ids))
            assert len(ids)<2**31
            # Zero-valued sentinel exactly reproduces dense padding.
            ids.append(0);values.append(0)
            dtype=torch.int16 if max(values)<=32767 else torch.int32
            assert max(values)<2**31
            self.register_buffer('keys'+str(h),torch.tensor(keys,dtype=torch.int32))
            self.register_buffer('offsets'+str(h),torch.tensor(offsets,dtype=torch.int32))
            self.register_buffer('ids'+str(h),torch.tensor(ids,dtype=torch.int16))
            self.register_buffer('counts'+str(h),torch.tensor(values,dtype=dtype))
    def update(self,p,key,h):
        keys=getattr(self,'keys'+str(h))
        if not keys.numel():return p
        q=key.contiguous().to(torch.int32)
        ix=torch.searchsorted(keys,q).clamp_max(len(keys)-1)
        offsets=getattr(self,'offsets'+str(h))
        starts=offsets[ix].long()
        lens=offsets[ix+1].long()-starts
        slots=torch.arange(self.cap,device=key.device)
        valid=(slots<lens.unsqueeze(-1))&(keys[ix]==q).unsqueeze(-1)
        ids0=getattr(self,'ids'+str(h))
        take=torch.where(valid,starts.unsqueeze(-1)+slots,len(ids0)-1)
        ids=ids0[take].long()
        c=getattr(self,'counts'+str(h))[take].float()
        p=p.mul(10).scatter_add(-1,ids,c)
        return p/(10+c.sum(-1,keepdim=True))


class LogPackedPrior(PackedPrior):
    """Compile the exact interpolated count prior as sparse log corrections."""
    def __init__(self,train,v,order,cap=16):
        super().__init__(train,v,order,cap)
        # Compute from the untouched counts before replacing buffers.
        for h in range(1,order):
            keys=getattr(self,'keys'+str(h))
            off=getattr(self,'offsets'+str(h)).long()
            ids=getattr(self,'ids'+str(h)).long()[:-1]
            counts=getattr(self,'counts'+str(h)).float()[:-1]
            lengths=off[1:]-off[:-1]
            rows=torch.repeat_interleave(torch.arange(len(keys)),lengths)
            sums=torch.zeros(len(keys)).scatter_add_(0,rows,counts)
            base=self.unigram[ids]
            if h==2 and ids.numel():
                k1=self.keys1
                q=(keys[rows]%v).to(torch.int32)
                if k1.numel():
                    ix=torch.searchsorted(k1,q).clamp_max(len(k1)-1)
                    o=self.offsets1.long()
                    slots=torch.arange(cap)
                    take=o[ix,None]+slots
                    valid=(take<o[ix+1,None])&(k1[ix,None]==q[:,None])
                    take=torch.where(valid,take,len(self.ids1)-1)
                    c=self.counts1[take].float()
                    matched=(c*(self.ids1[take].long()==ids[:,None])).sum(-1)
                    base=(10*base+matched)/(10+c.sum(-1))
            correction=torch.log1p(counts/(10*base))
            self.register_buffer('delta'+str(h),torch.cat((correction,torch.zeros(1))))
            self.register_buffer('norm'+str(h),-torch.log1p(sums/10))
        for h in range(1,order):
            delattr(self,'counts'+str(h))
    def update_log(self,p,key,h):
        keys=getattr(self,'keys'+str(h))
        if not keys.numel():return p
        q=key.contiguous().to(torch.int32)
        ix=torch.searchsorted(keys,q).clamp_max(len(keys)-1)
        off=getattr(self,'offsets'+str(h))
        start=off[ix].long()
        lens=off[ix+1].long()-start
        slots=torch.arange(self.cap,device=key.device)
        known=(keys[ix]==q)
        valid=(slots<lens.unsqueeze(-1))&known.unsqueeze(-1)
        ids0=getattr(self,'ids'+str(h))
        take=torch.where(valid,start.unsqueeze(-1)+slots,len(ids0)-1)
        ids=ids0[take].long()
        delta=getattr(self,'delta'+str(h))[take]
        norm=getattr(self,'norm'+str(h))[ix]*known
        return p.scatter_add(-1,ids,delta)+norm.unsqueeze(-1)
    def forward(self,x):
        p=self.unigram.log().expand(*x.shape,self.v)
        if self.order>=2:p=self.update_log(p,x,1)
        if self.order>=3 and x.size(1)>1:
            p=torch.cat((p[:,:1],self.update_log(p[:,1:],x[:,:-1]*self.v+x[:,1:],2)),1)
        return p

@torch.no_grad()
def log_audit(train,folds,v,context):
    start=time.perf_counter();checks=[]
    for part in [train]+[retained(folds,f) for f in range(4)]:
        original=PackedPrior(part,v,3);compiled=LogPackedPrior(part,v,3)
        x,_=batch(part,torch.linspace(0,len(part)-context-1,64).long(),context)
        g=torch.Generator().manual_seed(33)
        y=torch.randint(v,(32,context),generator=g)
        err=0.
        for xx in (x,x[:,:1],x[:,:2],y):
            err=max(err,float((original(xx)-compiled(xx)).abs().max()))
            assert torch.allclose(original(xx),compiled(xx),rtol=0,atol=5e-5),err
        checks.append(dict(original_bytes=memory_bytes(original),compiled_bytes=memory_bytes(compiled),max_logit_abs_diff=err))
    return dict(kind='log_compile_audit',checks=checks,audit_seconds=time.perf_counter()-start)

def retained(folds,f):
    kept=[]
    for j,part in enumerate(folds):
        if j!=f:
            if kept:kept.append(torch.tensor([256],dtype=torch.long))
            kept.append(part)
    return torch.cat(kept)

@torch.no_grad()
def packing_audit(train,folds,v,context):
    # Exhaustively compare all stored keys, IDs and counts including padding,
    # then compare predicted logits on deterministic train-only windows.
    start=time.perf_counter();checks=[]
    for part in [train]+[retained(folds,f) for f in range(4)]:
        dense=SparsePrior(part,v,3);packed=PackedPrior(part,v,3)
        assert torch.equal(dense.unigram,packed.unigram)
        for h in (1,2):
            k=getattr(packed,'keys'+str(h)).long()
            assert torch.equal(k,getattr(dense,'keys'+str(h)))
            off=getattr(packed,'offsets'+str(h)).long()
            ids=getattr(packed,'ids'+str(h))
            c=getattr(packed,'counts'+str(h))
            slots=torch.arange(16)
            valid=slots<(off[1:]-off[:-1]).unsqueeze(-1)
            take=torch.where(valid,off[:-1].unsqueeze(-1)+slots,len(ids)-1)
            assert torch.equal(ids[take].long(),getattr(dense,'ids'+str(h)))
            assert torch.equal(c[take].float(),getattr(dense,'counts'+str(h)))
        starts=torch.linspace(0,len(part)-context-1,64).long()
        x,_=batch(part,starts,context)
        g=torch.Generator().manual_seed(31)
        y=torch.randint(v,(32,context),generator=g)
        err=0.
        for xx in (x,x[:,:1],x[:,:2],y):
            err=max(err,float((dense(xx)-packed(xx)).abs().max()))
            assert torch.allclose(dense(xx),packed(xx),rtol=0,atol=1e-6)
        checks.append(dict(dense_bytes=memory_bytes(dense),packed_bytes=memory_bytes(packed),max_logit_abs_diff=err))
    return dict(kind='packing_audit',checks=checks,audit_seconds=time.perf_counter()-start)

class CapacityLM(torch.nn.Module):
    def __init__(self,v,t,d,depth,local=False):
        super().__init__();self.local=local
        self.e=torch.nn.Embedding(v,d);self.p=torch.nn.Embedding(t,d)
        self.layers=torch.nn.ModuleList([] if local else [torch.nn.TransformerEncoderLayer(d,4,2*d,0,batch_first=True,norm_first=True) for _ in range(depth)])
        if local:
            self.mix=torch.nn.Sequential(torch.nn.Linear(4*d,2*d),torch.nn.GELU(),torch.nn.Linear(2*d,d),torch.nn.LayerNorm(d))
        self.head=torch.nn.Linear(d,v)
    def forward(self,x,hidden=False):
        e=self.e(x)
        h=e+self.p(torch.arange(x.size(1),device=x.device))
        if self.local:
            # Only current and past token embeddings; no future leakage.
            prev1=F.pad(e,(0,0,1,0))[:,:x.size(1)]
            prev2=F.pad(e,(0,0,2,0))[:,:x.size(1)]
            past=prev1.cumsum(1)/torch.arange(1,x.size(1)+1,device=x.device,dtype=e.dtype).view(1,-1,1)
            h=h+self.mix(torch.cat((e,prev1,prev2,past),dim=-1))
            return h if hidden else self.head(h)
        mask=torch.ones(x.size(1),x.size(1),dtype=torch.bool,device=x.device).triu(1)
        for layer in self.layers:h=layer(h,src_mask=mask)
        return h if hidden else self.head(h)

class PriorResidual(CapacityLM):
    def __init__(self,v,t,prior,mode,d,depth,local=False):
        super().__init__(v,t,d,depth,local);self.prior=prior;self.mode=mode
        with torch.no_grad():self.head.weight.zero_();self.head.bias.zero_()
        if mode=='adaptive':
            self.gate=torch.nn.Linear(d,1)
            with torch.no_grad():self.gate.weight.zero_();self.gate.bias.zero_()
    def forward(self,x,hidden=False):
        h=super().forward(x,True)
        if hidden:return h
        logits=self.head(h)
        p=self.prior(x)
        if self.mode in ('half','adaptive'):
            u=self.prior.unigram.log()
            strength=.5 if self.mode=='half' else self.gate(h).sigmoid()
            p=u+strength*(p-u)
        return logits+p

def memory_bytes(m):
    return sum(x.numel()*x.element_size() for x in m.buffers())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=1200)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--pieces',type=int,default=512)
    p.add_argument('--train-chars',type=int,default=100000)
    p.add_argument('--eval-chars',type=int,default=40000)
    p.add_argument('--output',default='results/E33.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    targets=(5.5,5.0,4.8,4.6,4.5,4.4,4.3,4.2,4.1,4.0,3.9,3.8)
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
    modes=['random','zero_head','cross_adaptive','tiny_packed_half','tiny_packed_cross_adaptive','local_packed_cross_adaptive','local_log_packed_cross_adaptive','local_log_packed_half']
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            torch.manual_seed(seed+100);start=time.perf_counter();prior_bytes=0;fold_priors=[]
            local=mode.startswith('local_');tiny=mode.startswith('tiny_') or local;d,depth=(32,1) if tiny else (64,2)
            packed='packed_' in mode;compiled='log_' in mode
            core=mode.removeprefix('tiny_').removeprefix('local_').removeprefix('log_').removeprefix('packed_');base_mode=core.removeprefix('cross_')
            prior_cls=LogPackedPrior if compiled else (PackedPrior if packed else SparsePrior)
            if core in ('random','zero_head'):
                m=CapacityLM(v,a.context,d,depth,local)
                if core=='zero_head':
                    with torch.no_grad():m.head.weight.zero_();m.head.bias.zero_()
            else:
                prior=prior_cls(train,v,{'unigram':1,'half':3,'adaptive':3}[base_mode])
                prior_bytes=memory_bytes(prior);m=PriorResidual(v,a.context,prior,base_mode,d,depth,local)
                if core.startswith('cross_'):
                    for f in range(4):
                        # Avoid artificial adjacency between retained folds via separator.
                        kept=[]
                        for j,part in enumerate(folds):
                            if j!=f:
                                if kept:kept.append(torch.tensor([256],dtype=torch.long))
                                kept.append(part)
                        fold_priors.append(prior_cls(torch.cat(kept),v,3))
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
            wall=time.perf_counter()-start;t=time.perf_counter();final=evaluate(m,test,a.context);final_test_seconds=time.perf_counter()-t
            for h in hits.values():
                tt=time.perf_counter();m.load_state_dict(snapshots[h['step']]);h['test']=evaluate(m,test,a.context);h['test_seconds']=time.perf_counter()-tt;h['cold_total_seconds']=data_seconds+h['wall']+h['test_seconds']
            test_seconds=time.perf_counter()-t
            emit(dict(kind='final_test',seed=seed,mode=mode,packed=packed,compiled=compiled,local=local,params=params,width=d,depth=depth,weight_bytes=sum(p.numel()*p.element_size() for p in m.parameters()),update_seconds=update_seconds,prior_bytes=prior_bytes,training_prior_bytes=training_prior_bytes,gate_validation=gate_summary,prep=prep,compute=prep+update_seconds,validation_seconds=validation_seconds,wall=wall,full_wall=wall+test_seconds+data_seconds,test_seconds=test_seconds,final_test_seconds=final_test_seconds,final_validation=metrics,final_cold_seconds=wall+final_test_seconds+data_seconds,steps=a.steps,tokens=a.steps*a.batch*a.context,hits=hits,test=final))
    for order,kind in enumerate(('unigram','bigram','trigram'),1):
        t=time.perf_counter();prior=SparsePrior(train,v,order);prep=time.perf_counter()-t
        validation=evaluate(prior,val,a.context);val_wall=time.perf_counter()-t
        test_metrics=evaluate(prior,test,a.context)
        emit(dict(kind='prior_only',mode=kind,params=0,prior_bytes=memory_bytes(prior),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics))

    t=time.perf_counter();prior=SparsePrior(train,v,3)
    class HalfOnly(torch.nn.Module):
        def __init__(self,p):super().__init__();self.p=p
        def forward(self,x):
            u=self.p.unigram.log()
            return u+.5*(self.p(x)-u)
    m=HalfOnly(prior);prep=time.perf_counter()-t
    validation=evaluate(m,val,a.context);val_wall=time.perf_counter()-t
    test_metrics=evaluate(m,test,a.context)
    emit(dict(kind='prior_only',mode='half',params=0,prior_bytes=memory_bytes(prior),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics))

    # Audit after all metrics are recorded; no test-driven changes.
    emit(packing_audit(train,folds,v,a.context))
    emit(log_audit(train,folds,v,a.context))

if __name__=='__main__':main()
