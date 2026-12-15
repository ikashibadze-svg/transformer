
"""E25: document-disjoint lexical-token language modeling.
Primary val NLL 4.5; diagnostic 5.5/5.0; stringent 4.0.
Compare paired seeds against random and zero-head; at target and final,
test NLL must be <= comparator + .02 in each seed. No test/val fitting.
Train-only tokenizer, reversible frequent pieces with byte fallback.
"""
import argparse, copy, hashlib, json, re, time, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM,batch,evaluate
from e23_residual_prior import ResidualLM

BOOKS={'train':[84,1342,1661],'val':[74],'test':[2701]}
TOKEN=re.compile(r'\s*\w+|\s*[^\w\s]|\s+',re.UNICODE)

def get_book(book,limit):
    path=Path('e25_pg'+str(book)+'.txt')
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

def load_data(a):
    texts={s:[get_book(k,a.train_chars if s=='train' else a.eval_chars) for k in ids] for s,ids in BOOKS.items()}
    digests={s:[hashlib.sha256(t.encode()).hexdigest() for t in ts] for s,ts in texts.items()}
    assert len({d for group in digests.values() for d in group})==5
    counts=Counter(p for t in texts['train'] for p in TOKEN.findall(t))
    lookup={p:i+257 for i,(p,n) in enumerate(sorted(counts.items(),key=lambda x:(-x[1],x[0]))[:a.pieces])}
    v=257+len(lookup)
    encoded={};fallback={}
    for s,ts in texts.items():
        seq=[];nbyte=0
        for j,t in enumerate(ts):
            if j:seq.append(256)
            for p in TOKEN.findall(t):
                if p in lookup:seq.append(lookup[p])
                else:
                    b=p.encode();seq.extend(b);nbyte+=len(b)
        encoded[s]=torch.tensor(seq,dtype=torch.long)
        fallback[s]=nbyte/len(seq)
    # Exact long-span overlap diagnostic, not a feature or selection rule.
    source=encoded['train'].tolist()
    grams=set(zip(*(source[i:] for i in range(16))))
    overlap={}
    for s in ('val','test'):
        x=encoded[s].tolist();overlap[s]=sum(g in grams for g in zip(*(x[i:] for i in range(16))))/max(1,len(x)-15)
    return encoded,v,dict(digests=digests,books=BOOKS,fallback_fraction=fallback,overlap16=overlap,sizes={s:len(x) for s,x in encoded.items()})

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

class PriorResidual(LM):
    def __init__(self,v,t,prior):
        super().__init__(v,t=t);self.prior=prior
        with torch.no_grad():self.head.weight.zero_();self.head.bias.zero_()
    def forward(self,x,hidden=False):
        h=super().forward(x,hidden)
        return h if hidden else h+self.prior(x)

def memory_bytes(m):
    return sum(x.numel()*x.element_size() for x in m.buffers())

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=400)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--pieces',type=int,default=512)
    p.add_argument('--train-chars',type=int,default=100000)
    p.add_argument('--eval-chars',type=int,default=40000)
    p.add_argument('--output',default='results/E25.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    targets=(5.5,5.0,4.5,4.0)
    t=time.perf_counter();data,v,meta=load_data(a);data_seconds=time.perf_counter()-t
    train,val,test=[data[k] for k in ('train','val','test')]
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text('')
    def emit(r):
        line=json.dumps(r,allow_nan=False);print(line,flush=True)
        with open(a.output,'a') as f:f.write(line+'\n')
    emit(dict(kind='data',config=vars(a),vocab=v,data_seconds=data_seconds,targets=targets,torch=torch.__version__,**meta))
    modes=['random','zero_head','unigram','bigram','trigram']
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            torch.manual_seed(seed+100);start=time.perf_counter();prior_bytes=0
            if mode=='random':m=LM(v,t=a.context)
            elif mode=='zero_head':m=ResidualLM(v,a.context,torch.empty(0))
            else:
                prior=SparsePrior(train,v,{'unigram':1,'bigram':2,'trigram':3}[mode])
                prior_bytes=memory_bytes(prior);m=PriorResidual(v,a.context,prior)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+200)
            prep=time.perf_counter()-start;params=sum(p.numel() for p in m.parameters())
            update_seconds=0.;validation_seconds=0.;hits={};snapshots={}
            for step in range(a.steps+1):
                if step:
                    t=time.perf_counter()
                    x,y=batch(train,torch.randint(len(train)-a.context,(a.batch,),generator=g),a.context)
                    loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
                    opt.zero_grad();loss.backward();opt.step();update_seconds+=time.perf_counter()-t
                if step not in (0,1,2,5,10,20,25) and step%50 and step!=a.steps:continue
                t=time.perf_counter();metrics=evaluate(m,val,a.context);validation_seconds+=time.perf_counter()-t
                for target in targets:
                    k=str(target)
                    if metrics['nll']<=target and k not in hits:
                        if step not in snapshots:snapshots[step]=copy.deepcopy(m.state_dict())
                        hits[k]=dict(step=step,tokens=step*a.batch*a.context,wall=time.perf_counter()-start,compute=prep+update_seconds,validation=metrics)
                emit(dict(kind='checkpoint',seed=seed,mode=mode,step=step,wall=time.perf_counter()-start,compute=prep+update_seconds,validation_seconds=validation_seconds,validation=metrics))
            wall=time.perf_counter()-start;t=time.perf_counter();final=evaluate(m,test,a.context)
            for h in hits.values():
                m.load_state_dict(snapshots[h['step']]);h['test']=evaluate(m,test,a.context)
            test_seconds=time.perf_counter()-t
            emit(dict(kind='final_test',seed=seed,mode=mode,params=params,prior_bytes=prior_bytes,prep=prep,compute=prep+update_seconds,validation_seconds=validation_seconds,wall=wall,full_wall=wall+test_seconds+data_seconds,test_seconds=test_seconds,steps=a.steps,tokens=a.steps*a.batch*a.context,hits=hits,test=final))
    for order,kind in enumerate(('unigram','bigram','trigram'),1):
        t=time.perf_counter();prior=SparsePrior(train,v,order);prep=time.perf_counter()-t
        validation=evaluate(prior,val,a.context);val_wall=time.perf_counter()-t
        test_metrics=evaluate(prior,test,a.context)
        emit(dict(kind='prior_only',mode=kind,params=0,prior_bytes=memory_bytes(prior),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics))

if __name__=='__main__':main()
