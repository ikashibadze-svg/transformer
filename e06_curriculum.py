import argparse, random, time, json, statistics
import torch
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(16,32)
        self.p=nn.Embedding(3,32)
        self.b=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,0,batch_first=True),1,enable_nested_tensor=False)
        self.o=nn.Linear(32,8)
    def forward(self,x):
        return self.o(self.b(self.e(x)+self.p(torch.arange(3)))[:,-1])

def run(seed, mode, a):
    rng=random.Random(seed)
    perms=[]
    for k in range(2):
        p=list(range(8)); rng.shuffle(p); perms.append(p)
    pairs=[(i,j) for i in range(8) for j in range(i,8)]
    rng.shuffle(pairs)
    def data(k, pairs):
        p=perms[k%2]; inv={v:i for i,v in enumerate(p)}
        return torch.tensor([[8+k,x,y,p[(inv[x]+inv[y]+k)%8]] for i,j in pairs for x,y in ([(i,j),(j,i)] if i!=j else [(i,j)])])
    ds=[data(k,pairs[:27]) for k in range(4)]
    tests=[data(k,pairs[27:]) for k in range(4)]
    torch.manual_seed(seed+100)
    m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(seed+200)
    order=random.Random(seed+300)
    hits={}; step=0; start=time.perf_counter(); opttime=0.; planning=0.
    def grad(b):
        return torch.cat([g.flatten() for g in torch.autograd.grad(F.cross_entropy(m(b[:,:3]),b[:,3]),tuple(m.parameters()))])
    for epoch in range(a.epochs):
        # Same sampled examples and homogeneous minibatches in every condition.
        batches=[[(k,ds[k][torch.randint(len(ds[k]),(32,),generator=gen)]) for _ in range(4)] for k in range(4)]
        t=time.perf_counter()
        if mode=='random':
            queue=sum(batches,[]); order.shuffle(queue)
        elif mode=='operation':
            ks=list(range(4)); order.shuffle(ks); queue=sum([batches[k] for k in ks],[])
        elif mode=='structure':
            groups=[[0,2],[1,3]]; order.shuffle(groups)
            queue=[]
            for g in groups:
                if order.random()<.5:g.reverse()
                for j in range(4):
                    queue.extend(batches[k][j] for k in g)
        else:
            # Greedy ordering using gradients at the beginning of the epoch.
            pool=sum(batches,[]); gs=[F.normalize(grad(b),dim=0) for k,b in pool]
            idx=order.randrange(len(pool)); queue=[pool[idx]]; left=set(range(len(pool)))-{idx}
            while left:
                nxt=max(sorted(left),key=lambda j:float(gs[idx]@gs[j]))
                queue.append(pool[nxt]); left.remove(nxt); idx=nxt
        planning+=time.perf_counter()-t
        for k,b in queue:
            t=time.perf_counter()
            loss=F.cross_entropy(m(b[:,:3]),b[:,3]);opt.zero_grad();loss.backward();opt.step()
            opttime+=time.perf_counter()-t;step+=1
        # Compare only at matched-exposure boundaries.
        with torch.no_grad():
            def metrics(data):
                return statistics.mean(float((m(d[:,:3]).argmax(-1)==d[:,3]).float().mean()) for d in data)
            tr=metrics(ds); te=metrics(tests)
            tl=statistics.mean(float(F.cross_entropy(m(d[:,:3]),d[:,3])) for d in tests)
        for name,v in [('train',tr),('test',te)]:
            for q in [.5,.8,.95,1.]:
                key=f'{name}_{int(q*100)}'
                if v>=q and key not in hits:
                    hits[key]=dict(step=step,tokens=step*96,seconds=time.perf_counter()-start)
        row=dict(seed=seed,mode=mode,epoch=epoch+1,step=step,train=tr,test=te,test_loss=tl,hits=hits,seconds=time.perf_counter()-start,planning_seconds=planning,optimization_seconds=opttime)
        with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=64)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e06.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    modes=['random','operation','structure','gradient']
    rows=[run(s,m,a) for s in range(a.seeds) for m in modes]
    for m in modes:
        rs=[r for r in rows if r['mode']==m]
        print('SUMMARY',m,'test',statistics.mean(r['test'] for r in rs),'loss',statistics.mean(r['test_loss'] for r in rs),'seconds',statistics.mean(r['seconds'] for r in rs))
        for key in ['train_50','train_80','train_95','train_100','test_80']:
            h=[r['hits'][key] for r in rs if key in r['hits']]
            print(key,'reached',len(h),'/',len(rs),'mean_steps',statistics.mean(x['step'] for x in h) if h else None,'mean_seconds',statistics.mean(x['seconds'] for x in h) if h else None)
