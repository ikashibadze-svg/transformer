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

def run(seed, unity, a):
    r=random.Random(seed)
    ps=[]
    for k in range(4):
        p=list(range(8)); r.shuffle(p); ps.append(p)
    pairs=[(i,j) for i in range(8) for j in range(i,8)]
    r.shuffle(pairs)
    def data(k, pairs):
        p=ps[0 if k<unity else k]
        inv={v:i for i,v in enumerate(p)}
        return torch.tensor([[8+k,x,y,p[(inv[x]+inv[y]+k)%8]] for i,j in pairs for x,y in ([(i,j),(j,i)] if i!=j else [(i,j)])])
    ds=[data(k,pairs[:27]) for k in range(4)]
    test=data(0,pairs[27:])
    torch.manual_seed(seed+100)
    m=Model()
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    thresholds=[.5,.8,.95,1.]
    hits={}
    train_seconds=0.
    def accuracy(d):
        return float((m(d[:,:3]).argmax(-1)==d[:,3]).float().mean())
    def gradients():
        gs=[]
        for d in ds:
            loss=F.cross_entropy(m(d[:,:3]),d[:,3])
            g=torch.autograd.grad(loss,tuple(m.parameters()))
            gs.append(torch.cat([v.flatten() for v in g]))
        return [float(F.cosine_similarity(gs[0],g,dim=0)) for g in gs[1:]]
    for step in range(1,a.steps+1):
        start=time.perf_counter()
        d=ds[(step-1)%4]
        b=d[torch.randint(len(d),(32,))]
        loss=F.cross_entropy(m(b[:,:3]),b[:,3])
        opt.zero_grad();loss.backward();opt.step()
        train_seconds+=time.perf_counter()-start
        if step%25 and step!=a.steps: continue
        with torch.no_grad():
            tr=accuracy(ds[0]); te=accuracy(test)
            alltr=statistics.mean(accuracy(d) for d in ds)
        for name,value in [('primary',tr),('all',alltr),('test',te)]:
            for threshold in thresholds:
                key=f'{name}_{int(threshold*100)}'
                if value>=threshold and key not in hits:
                    hits[key]=dict(step=step,tokens=step*96,seconds=train_seconds)
        if step%250==0 or step==a.steps:
            row=dict(seed=seed,unity=unity,step=step,train=tr,all_train=alltr,test=te,gradient_cos=gradients(),hits=hits,train_seconds=train_seconds)
            with open(a.output,'a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)
    return row

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e05.jsonl')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    open(a.output,'w').close()
    rows=[run(s,u,a) for s in range(a.seeds) for u in range(1,5)]
    for u in range(1,5):
        rs=[r for r in rows if r['unity']==u]
        print('SUMMARY',u,'test',statistics.mean(r['test'] for r in rs))
        for key in ['primary_50','primary_80','primary_95','primary_100','all_95','test_80']:
            h=[r['hits'][key] for r in rs if key in r['hits']]
            print(key,'reached',len(h),'/',len(rs),'mean_steps',statistics.mean(x['step'] for x in h) if h else None,'mean_seconds',statistics.mean(x['seconds'] for x in h) if h else None)
