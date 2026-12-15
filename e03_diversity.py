import argparse, random, json, time
from statistics import mean
import torch
import torch.nn.functional as F
from experiment import MiniGPT

# All conditions have identical primary examples and auxiliary example counts.
# Shared operations are distinct affine combinations on a hidden cyclic space.
def run(seed, mode, args):
    rng=random.Random(seed)
    perms=[]
    for _ in range(4):
        p=list(range(16)); rng.shuffle(p); perms.append(p)
    pairs=[(i,j) for i in range(16) for j in range(i,16)]
    rng.shuffle(pairs)
    def expand(ps):
        return [(i,j) for i,j in ps]+[(j,i) for i,j in ps if i!=j]
    train=expand(pairs[:102]); test=expand(pairs[102:])
    def encode(op, ps, independent=False, noise=False):
        p=perms[op if independent else 0]
        inv={v:i for i,v in enumerate(p)}
        coeff=[(1,1),(1,-1),(1,2),(2,1)][op]
        return torch.tensor([[16+op,i,j,20,rng.randrange(16) if noise else p[(coeff[0]*inv[i]+coeff[1]*inv[j])%16]] for i,j in ps])
    primary=encode(0,train)
    target=encode(0,test)
    aux=[]
    for k in range(3):
        op={'single':0,'shared2':1,'shared4':k+1,'independent4':k+1,'random4':k+1}[mode]
        aux.append(encode(op,train,mode=='independent4',mode=='random4'))
    # Primary gets exactly 1/4 of batches; single receives repetitions instead.
    data=torch.stack([primary]+aux)
    torch.manual_seed(seed+1000)
    model=MiniGPT()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    start=time.perf_counter()
    def acc(d):
        return float((model(d[:,:-1])[:,-1].argmax(-1)==d[:,-1]).float().mean())
    for step in range(1,args.steps+1):
        group=(step-1)%4
        b=data[group,torch.randint(len(train),(args.batch,))]
        logits=model(b[:,:-1])
        loss=F.cross_entropy(logits.reshape(-1,32),b[:,1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step%args.interval==0 or step==args.steps:
            model.eval()
            with torch.no_grad():
                row=dict(seed=seed,mode=mode,step=step,train=acc(primary),test=acc(target),tokens=step*args.batch*4,seconds=time.perf_counter()-start)
            model.train()
            with open(args.output,'a') as f: f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
    return row['test']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--seeds',type=int,default=2)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--interval',type=int,default=500)
    p.add_argument('--output',default='e03.jsonl')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    with open(a.output,'w'): pass
    for mode in ['single','shared2','shared4','independent4','random4']:
        scores=[run(s,mode,a) for s in range(a.seeds)]
        print('SUMMARY',mode,'mean=',mean(scores),'scores=',scores,flush=True)
