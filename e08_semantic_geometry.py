import argparse, random, json, time, statistics
import torch
from torch import nn
import torch.nn.functional as F

# 32 opaque entities: five binary latent attributes.
# Eight context families, each with two possible continuation tokens.
# Shared condition repeats each of the first three attributes in two
# distinct contexts. Independent condition permutes auxiliary labels
# while preserving their marginal frequencies.
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.e=nn.Embedding(64,48)
        self.p=nn.Embedding(4,48)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(48,4,96,0,batch_first=True,norm_first=True) for _ in range(2)])
        self.head=nn.Linear(48,64)
    def forward(self,x,states=False):
        h=self.e(x)+self.p(torch.arange(x.shape[1]))
        hs=[h]
        mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool).triu(1)
        for layer in self.layers:
            h=layer(h,src_mask=mask); hs.append(h)
        return hs if states else self.head(h)

def run(seed,mode,a):
    rng=random.Random(seed)
    ids=list(range(32));rng.shuffle(ids)
    bits=[[i>>j&1 for j in range(5)] for i in range(32)]
    attrs=[0,1,2,3,4,0,1,2]
    labels=[[b[j] for b in bits] for j in attrs]
    if mode=='independent':
        for k in range(5,8):
            rng.shuffle(labels[k])
    # Primary contexts held out on eight entities, auxiliary contexts
    # remain visible. All entities occur in training.
    held=set(rng.sample(range(32),8))
    def row(i,k):
        return [ids[i],32+k,40+2*k+labels[k][i]]
    train=torch.tensor([row(i,k) for i in range(32) for k in range(8) if not(i in held and k<3)])
    test=torch.tensor([row(i,k) for i in sorted(held) for k in range(3)])
    torch.manual_seed(seed+100)
    m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    gen=torch.Generator().manual_seed(seed+200)
    entities=torch.tensor(ids).view(-1,1)
    # Parallel offsets for each true attribute, using disjoint pairs.
    def geometry(h):
        h=F.normalize(h-h.mean(0),dim=-1)
        scores=[]
        for j in range(5):
            d=torch.stack([h[i|(1<<j)]-h[i] for i in range(32) if not(i>>j&1)])
            d=F.normalize(d,dim=-1)
            scores.append(float((d@d.T).triu(1).sum()/120))
        return scores
    def acc(d):
        return float((m(d[:,:2])[:,-1].argmax(-1)==d[:,2]).float().mean())
    start=time.perf_counter();hits={}
    for step in range(a.steps+1):
        if step:
            b=train[torch.randint(len(train),(32,),generator=gen)]
            loss=F.cross_entropy(m(b[:,:2])[:,-1],b[:,2])
            opt.zero_grad();loss.backward();opt.step()
        if step%a.interval and step!=a.steps:continue
        with torch.no_grad():
            tr=acc(train);te=acc(test)
            geo=[geometry(h[:,0]) for h in m(entities,True)]
            # Held-out analogies: estimate offset from other pairs,
            # then retrieve the unseen counterpart among all entities.
            analog=[]
            for h in m(entities,True):
                h=h[:,0]; correct=total=0
                for j in range(5):
                    pairs=[(i,i|(1<<j)) for i in range(32) if not(i>>j&1)]
                    for i,k in pairs:
                        if k not in held:continue
                        ref=[h[v]-h[u] for u,v in pairs if u not in held and v not in held]
                        if not ref:continue
                        q=h[i]+torch.stack(ref).mean(0)
                        sim=F.cosine_similarity(h,q[None],dim=-1);sim[i]=-2
                        correct+=int(sim.argmax()==k);total+=1
                analog.append(correct/max(total,1))
            for name,v in [('train',tr),('test',te),('analogy',analog[-1])]:
                for q in [.5,.8,.95]:
                    key=f'{name}_{int(q*100)}'
                    if v>=q and key not in hits:hits[key]=step
            rowout=dict(seed=seed,mode=mode,step=step,train=tr,test=te,geometry=geo,analogy=analog,hits=hits.copy(),tokens=step*64,seconds=time.perf_counter()-start)
        with open(a.output,'a') as f:f.write(json.dumps(rowout)+'\n')
    print(json.dumps(rowout),flush=True)
    return rowout

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--interval',type=int,default=100)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e08.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    rows=[run(s,m,a) for s in range(a.seeds) for m in ['shared','independent']]
    for m in ['shared','independent']:
        rs=[r for r in rows if r['mode']==m]
        print('SUMMARY',m,'test',statistics.mean(r['test'] for r in rs),'train',statistics.mean(r['train'] for r in rs),'analogy_by_layer',[statistics.mean(r['analogy'][j] for r in rs) for j in range(3)],'geometry_by_layer',[statistics.mean(v for r in rs for v in r['geometry'][j][:3]) for j in range(3)])
        for key in ['train_95','test_50','test_80','analogy_50','analogy_80']:
            h=[r['hits'][key] for r in rs if key in r['hits']]
            print(key,'reached',len(h),'/',len(rs),'mean_steps',statistics.mean(h) if h else None)
