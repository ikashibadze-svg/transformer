import argparse, random, time, json
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

class MiniGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32,64)
        self.pos = nn.Embedding(8,64)
        self.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,256,0.0,batch_first=True,norm_first=True,activation="gelu"),2)
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64,32)
    def forward(self,x):
        t=x.shape[1]
        h=self.emb(x)+self.pos(torch.arange(t))
        mask=torch.ones(t,t,dtype=torch.bool).triu(1)
        return self.head(self.norm(self.blocks(h,mask=mask)))

def run(args,seed):
    rng=random.Random(seed)
    # Hidden permutation of the cyclic group. No arithmetic rule is supplied to the model.
    p=list(range(16)); rng.shuffle(p)
    inv={v:i for i,v in enumerate(p)}
    pairs=[(a,b) for a in range(16) for b in range(16)]
    rng.shuffle(pairs)
    train,test=pairs[:192],pairs[192:]
    def encode(pairs,noise=False):
        return torch.tensor([[16,a,b,17,rng.randrange(16) if noise else p[(inv[a]+inv[b])%16]] for a,b in pairs])
    test=encode(test)
    full=encode(train)
    noisy=encode(train,True)
    for mode, data in [('small',full[:24]),('diverse',full),('random_labels',noisy)]:
        torch.manual_seed(seed)
        model=MiniGPT()
        opt=torch.optim.AdamW(model.parameters(),lr=0.001)
        start=time.perf_counter()
        for step in range(1,args.steps+1):
            batch=data[torch.randint(len(data),(args.batch,))]
            logits=model(batch[:,:-1])
            loss=F.cross_entropy(logits.reshape(-1,32),batch[:,1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            if step==1 or step%args.interval==0 or step==args.steps:
                model.eval()
                with torch.no_grad():
                    def acc(d):
                        return (model(d[:,:-1])[:,-1].argmax(-1)==d[:,-1]).float().mean().item()
                    row=dict(seed=seed,mode=mode,step=step,unique_examples=len(data),tokens=step*args.batch*4,loss=loss.item(),train_accuracy=acc(data),test_accuracy=acc(test),seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()))
                model.train()
                print(json.dumps(row),flush=True)
                with open(args.output,'a') as f: f.write(json.dumps(row)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--interval',type=int,default=100)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--seeds',type=int,default=3)
    parser.add_argument('--output',default='results.jsonl')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    Path(args.output).write_text('')
    for seed in range(args.seeds): run(args,seed)
