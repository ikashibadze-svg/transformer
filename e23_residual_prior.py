"""E23: preserve train-only conditional information as fixed logits.
Primary: time to validation NLL 1.90; diagnostic 2.50; stringent 1.80.
A speedup is eligible only if all paired seeds reach the threshold and
candidate test NLL is <= random test NLL + .02 in each seed, with no
final quality regression > .02. No test-guided adaptation or selection.
"""
import argparse, copy, json, math, time, urllib.request
from pathlib import Path
import torch
import torch.nn.functional as F
from e20_language import LM, corpus, batch, evaluate, acquire
from e22_relation_transfer import compile_head

class ResidualLM(LM):
    def __init__(self,v,t,prior):
        super().__init__(v,t=t)
        self.register_buffer('prior',prior)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.zero_()
    def forward(self,x,hidden=False):
        h=super().forward(x,hidden)
        if hidden or not self.prior.numel():
            return h
        # prior is log P(next | observed suffix), never a future token
        if self.prior.ndim==2:
            return h+self.prior[x]
        # First position: row v is the explicit one-character backoff.
        z=self.prior[-1,x[:,0]].unsqueeze(1)
        return h+torch.cat([z,self.prior[x[:,:-1],x[:,1:]]],dim=1)

def prior_from_train(train,v,mode):
    c=torch.bincount(train[:-1]*v+train[1:],minlength=v*v).reshape(v,v).float()
    back=(c+.1)/(c.sum(1,keepdim=True)+.1*v)
    if mode=='bigram':return back.log()
    cnt=torch.bincount((train[:-2]*v+train[1:-1])*v+train[2:],minlength=v**3).reshape(v,v,v).float()
    p=(cnt+10*back[None,:,:])/(cnt.sum(2,keepdim=True)+10)
    return torch.cat([p,back[None,:,:]],0).log()

class PriorOnly(torch.nn.Module):
    def __init__(self,p):
        super().__init__();self.register_buffer('p',p)
    def forward(self,x):
        if self.p.ndim==2:return self.p[x]
        return torch.cat([self.p[-1,x[:,0]].unsqueeze(1),self.p[x[:,:-1],x[:,1:]]],1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--text',default='christmas_carol_e23.txt')
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--seed-start',type=int,default=200)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--context',type=int,default=32)
    p.add_argument('--compile-windows',type=int,default=256)
    p.add_argument('--output',default='results/E23.jsonl')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    targets=(2.5,1.9,1.8)
    t=time.perf_counter()
    path=Path(a.text)
    if not path.exists():
        req=urllib.request.Request('https://www.gutenberg.org/cache/epub/46/pg46.txt',headers={'User-Agent':'CON research benchmark'})
        path.write_bytes(urllib.request.urlopen(req,timeout=60).read())
    (train,val,test),v,digest=corpus(a.text)
    assert digest not in ('efd58b87ae63a1261d1b68f01c61fdeecb3d38cdef8bd825587c70f8cf4fff13','7827346590738105ce9a3b14a0ba32ec7f4e6bd3290f2b2127e0de64abcd2644')
    data_seconds=time.perf_counter()-t
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text('')
    def emit(r):
        line=json.dumps(r,allow_nan=False);print(line,flush=True)
        with open(a.output,'a') as f:f.write(line+'\n')
    emit(dict(kind='data',config=vars(a),source='Gutenberg 46',digest=digest,vocab=v,sizes=[len(train),len(val),len(test)],data_seconds=data_seconds,targets=targets,torch=torch.__version__))
    # Identical Transformer architecture, optimizer, stream, steps and seed.
    # No excluded warmup. Rotate run order to reduce timing bias.
    modes=['random','e20','direct','zero_head','bigram_residual','trigram_residual']
    for i,seed in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            torch.manual_seed(seed+100)
            start=time.perf_counter()
            prior=torch.empty(0)
            if mode=='bigram_residual':prior=prior_from_train(train,v,'bigram')
            if mode=='trigram_residual':prior=prior_from_train(train,v,'trigram')
            if mode in ('random','e20','direct'):
                m=LM(v,t=a.context)
                if mode=='e20':acquire(m,train,v,a,'compiler',seed)
                if mode=='direct':compile_head(m,train,v,a,seed,'direct')
            else:m=ResidualLM(v,a.context,prior)
            opt=torch.optim.AdamW(m.parameters(),lr=.002)
            g=torch.Generator().manual_seed(seed+200)
            prep=time.perf_counter()-start
            params=sum(p.numel() for p in m.parameters())
            prior_bytes=prior.numel()*prior.element_size()
            update_seconds=0.;validation_seconds=0.;hits={};snapshots={}
            for step in range(a.steps+1):
                if step:
                    t=time.perf_counter()
                    x,y=batch(train,torch.randint(len(train)-a.context,(a.batch,),generator=g),a.context)
                    loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
                    opt.zero_grad();loss.backward();opt.step()
                    update_seconds+=time.perf_counter()-t
                if step not in (0,1,2,5,10,20,25) and step%50 and step!=a.steps:continue
                t=time.perf_counter()
                metrics=evaluate(m,val,a.context)
                validation_seconds+=time.perf_counter()-t
                for target in targets:
                    k=str(target)
                    if metrics['nll']<=target and k not in hits:
                        if step not in snapshots:snapshots[step]=copy.deepcopy(m.state_dict())
                        hits[k]=dict(step=step,tokens=step*a.batch*a.context,wall=time.perf_counter()-start,compute=prep+update_seconds,validation=metrics)
                emit(dict(kind='checkpoint',seed=seed,mode=mode,step=step,wall=time.perf_counter()-start,compute=prep+update_seconds,validation_seconds=validation_seconds,validation=metrics))
            total_wall=time.perf_counter()-start
            # All test calls after training, decisions frozen by val only.
            t=time.perf_counter()
            final=evaluate(m,test,a.context)
            for h in hits.values():
                m.load_state_dict(snapshots[h['step']])
                h['test']=evaluate(m,test,a.context)
            test_seconds=time.perf_counter()-t
            emit(dict(kind='final_test',seed=seed,mode=mode,params=params,prior_bytes=prior_bytes,prep=prep,compute=prep+update_seconds,validation_seconds=validation_seconds,wall=total_wall,full_wall=total_wall+test_seconds+data_seconds,test_seconds=test_seconds,steps=a.steps,tokens=a.steps*a.batch*a.context,hits=hits,test=final))
    # Standalone statistical baselines, recorded after all neural runs.
    for kind in ('bigram','trigram'):
        t=time.perf_counter();prior=prior_from_train(train,v,kind);m=PriorOnly(prior)
        prep=time.perf_counter()-t
        validation=evaluate(m,val,a.context);val_wall=time.perf_counter()-t
        test_metrics=evaluate(m,test,a.context)
        emit(dict(kind='prior_only',mode=kind,params=0,prior_bytes=prior.numel()*prior.element_size(),prep=prep,val_wall=val_wall,full_wall=time.perf_counter()-t+data_seconds,validation=validation,test=test_metrics))

if __name__=='__main__':main()
