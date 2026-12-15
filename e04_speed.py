import torch, random,time,json,argparse
from torch import nn
import torch.nn.functional as F
p=argparse.ArgumentParser()
p.add_argument('--seeds',type=int,default=5)
p.add_argument('--steps',type=int,default=1000)
p.add_argument('--threads',type=int,default=2)
p.add_argument('--output',default='e04_speed.jsonl')
args=p.parse_args()
torch.set_num_threads(args.threads)
open(args.output,'w').close()
class Model(nn.Module):
 def __init__(self):
  super().__init__(); self.e=nn.Embedding(16,32); self.p=nn.Embedding(3,32); self.b=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,0,batch_first=True),1,enable_nested_tensor=False); self.o=nn.Linear(32,8)
 def forward(self,x): return self.o(self.b(self.e(x)+self.p(torch.arange(3)))[:,-1])
for seed in range(args.seeds):
 r=random.Random(seed); ps=[]
 for k in range(4):
  p=list(range(8));r.shuffle(p);ps.append(p)
 pairs=[(i,j) for i in range(8) for j in range(i,8)];r.shuffle(pairs)
 def data(k, pairs, shared):
  p=ps[0 if shared else k]; inv={v:i for i,v in enumerate(p)}
  return torch.tensor([[8+k,a,b,p[(inv[a]+inv[b]+k)%8]] for i,j in pairs for a,b in ([(i,j),(j,i)] if i!=j else [(i,j)])])
 test=data(0,pairs[27:],True)
 for mode in ['shared','independent']:
  ds=[data(k,pairs[:27],mode=='shared') for k in range(4)]; torch.manual_seed(seed+100); m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.003); start=time.perf_counter(); first=None; first_test=None
  for step in range(1,args.steps+1):
   d=ds[(step-1)%4]; b=d[torch.randint(len(d),(32,))]; loss=F.cross_entropy(m(b[:,:3]),b[:,3]);opt.zero_grad();loss.backward();opt.step()
   if step%50==0 or step==args.steps:
    with torch.no_grad():
     pred=m(test[:,:3]); acc=(pred.argmax(-1)==test[:,3]).float().mean().item(); tr=(m(ds[0][:,:3]).argmax(-1)==ds[0][:,3]).float().mean().item(); tl=F.cross_entropy(pred,test[:,3]).item()
    if first is None and tr>=.95:first=step
    if first_test is None and acc>=.8:first_test=step
    row=dict(seed=seed,mode=mode,step=step,test=acc,train=tr,loss=tl,seconds=time.perf_counter()-start,first_train95=first,first_test80=first_test,tokens=step*32*3)
    with open(args.output,'a') as f:f.write(json.dumps(row)+'\n')
    if step==args.steps:print(json.dumps(row),flush=True)
