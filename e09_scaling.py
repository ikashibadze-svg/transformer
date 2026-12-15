import argparse,random,time,json,statistics
import torch
from torch import nn
import torch.nn.functional as F

class Model(nn.Module):
    def __init__(self,depth):
        super().__init__()
        self.e=nn.Embedding(128,48)
        self.p=nn.Embedding(2,48)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(48,4,96,0,batch_first=True,norm_first=True) for _ in range(depth)])
        self.head=nn.Linear(48,128)
    def forward(self,x,states=False):
        h=self.e(x)+self.p(torch.arange(x.shape[1])); hs=[h]
        mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool).triu(1)
        for l in self.layers:
            h=l(h,src_mask=mask);hs.append(h)
        return hs if states else self.head(h)

def run(seed,n,depth,a):
    rng=random.Random(seed)
    ids=list(range(32));rng.shuffle(ids)
    held=set(rng.sample(range(32),8))
    # 16 contexts per attribute, two attributes. All conditions retain
    # identical contexts and label marginals; only shared label count changes.
    attrs=[[i>>j&1 for i in range(32)] for j in range(2)]
    labels=[]
    for j in range(2):
        for k in range(16):
            noise=attrs[j].copy();rng.shuffle(noise)
            labels.append(attrs[j] if k<n else noise)
    def row(i,k):return [ids[i],32+k,64+2*k+labels[k][i]]
    train=torch.tensor([row(i,k) for i in range(32) for k in range(32) if not(i in held and k%16==0)])
    test=torch.tensor([row(i,k) for i in sorted(held) for k in [0,16]])
    torch.manual_seed(seed+100)
    m=Model(depth);opt=torch.optim.AdamW(m.parameters(),lr=.002)
    gen=torch.Generator().manual_seed(seed+200)
    entities=torch.tensor(ids).view(-1,1)
    hits={};start=time.perf_counter();train_time=0.
    def diagnostics(h):
        z=F.normalize(h-h.mean(0),dim=-1); geo=[]; correct=total=0
        for j in range(2):
            pairs=[(i,i|(1<<j)) for i in range(32) if not(i>>j&1)]
            d=F.normalize(torch.stack([z[v]-z[u] for u,v in pairs]),dim=-1)
            geo.append(float((d@d.T).triu(1).sum()/120))
            ref=[h[v]-h[u] for u,v in pairs if u not in held and v not in held]
            if not ref:continue
            offset=torch.stack(ref).mean(0)
            for u,v in pairs:
                if (u in held)==(v in held):continue
                src,dst,sign=(u,v,1) if v in held else (v,u,-1)
                sim=F.cosine_similarity(h,(h[src]+sign*offset)[None],dim=-1);sim[src]=-2
                correct+=int(sim.argmax()==dst);total+=1
        return statistics.mean(geo),correct/max(total,1)
    def acc(d):
        return float((m(d[:,:2])[:,-1].argmax(-1)==d[:,2]).float().mean())
    for step in range(a.steps+1):
        if step:
            t=time.perf_counter()
            b=train[torch.randint(len(train),(32,),generator=gen)]
            loss=F.cross_entropy(m(b[:,:2])[:,-1],b[:,2])
            opt.zero_grad();loss.backward();opt.step()
            train_time+=time.perf_counter()-t
        if step%a.interval and step!=a.steps:continue
        with torch.no_grad():
            tr=acc(train);te=acc(test)
            diag=[diagnostics(h[:,0]) for h in m(entities,True)]
        for name,val in [('train95',tr/.95),('test80',te/.8),('analogy50',diag[-1][1]/.5),('geometry30',diag[-1][0]/.3)]:
            if val>=1 and name not in hits:hits[name]={'step':step,'tokens':step*64,'train_seconds':train_time}
        rowout=dict(seed=seed,projections=n,depth=depth,step=step,train=tr,test=te,geometry=[x[0] for x in diag],analogy=[x[1] for x in diag],hits=hits.copy(),tokens=step*64,train_seconds=train_time,seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in m.parameters()))
        with open(a.output,'a') as f:f.write(json.dumps(rowout)+'\n')
    print(json.dumps(rowout),flush=True)
    return rowout

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--interval',type=int,default=100)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--depths',default='2')
    p.add_argument('--projections',default='1,2,4,8,16')
    p.add_argument('--output',default='e09.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    depths=list(map(int,a.depths.split(',')));ns=list(map(int,a.projections.split(',')))
    for depth in depths:
        for n in ns:
            rs=[run(s,n,depth,a) for s in range(a.seeds)]
            print('SUMMARY',depth,n, 'test',statistics.mean(r['test'] for r in rs),'geometry',statistics.mean(r['geometry'][-1] for r in rs),'analogy',statistics.mean(r['analogy'][-1] for r in rs),'train_seconds',statistics.mean(r['train_seconds'] for r in rs),flush=True)
            for key in ['train95','test80','analogy50','geometry30']:
                h=[r['hits'][key] for r in rs if key in r['hits']]
                print(key,'reached',len(h),'/',len(rs),'mean_steps',statistics.mean(x['step'] for x in h) if h else None,flush=True)
