import argparse,inspect,json,statistics,time
import torch
import torch.nn.functional as F
import e14_3_attention as base

src=inspect.getsource(base.run)
needle='m.head.weight.copy_(w[:-1].T);m.head.bias.copy_(w[-1])'
assert src.count(needle)==1
extra='''
            # Audit direct closure from training observations only.
            closure_correct=closure_count=0
            if mode!='random':
                for entity,c,label in test.tolist():
                    j,sign=mapping[c]
                    value=reps[j][entity]
                    if torch.isfinite(value):
                        closure_count+=1
                        closure_correct+=int(int(value if sign==1 else 1-value)==label)
            closure=dict(covered=closure_count,total=len(test),correct=closure_correct)
            # No test labels or test features enter either fit.
            if a.variant=='residual':
                # Fit remaining training logit error in the existing hidden space.
                pred=m(inputs(rows))[:,-1]
                delta=y-pred
                dw=torch.linalg.solve(h.T@h+.1*torch.eye(h.shape[1]),h.T@delta)
                m.head.weight.add_(dw[:-1].T);m.head.bias.add_(dw[-1])
            if a.variant=='balanced':
                # Fit context-balanced binary margins instead of one-hot logits.
                yy=torch.zeros_like(y)
                yy[torch.arange(len(rows)),64+2*rows[:,1]]= -2
                yy[torch.arange(len(rows)),64+2*rows[:,1]+1]= -2
                yy[torch.arange(len(rows)),targets(rows)]=2
                ww=torch.linalg.solve(h.T@h+.1*torch.eye(h.shape[1]),h.T@yy)
                m.head.weight.copy_(ww[:-1].T);m.head.bias.copy_(ww[-1])
'''
src=src.replace(needle,needle+extra)
# Move closure audit outside measured initialization, since it is evaluation only.
start=src.index('            # Audit direct closure')
end=src.index("            # No test labels",start)
audit=src[start:end]
src=src[:start]+src[end:]
anchor='    prep=time.perf_counter()-start'
assert src.count(anchor)==1
src=src.replace(anchor,anchor+'\n    closure=None\n    if mode=="full":\n'+ '\n'.join(line[8:] for line in audit.splitlines()) )
# audit lines need 8 spaces under if, original 12 -> remove 4, not 8
src=src.replace('    if mode=="full":\n'+ '\n'.join(line[8:] for line in audit.splitlines()),'    if mode=="full":\n'+ '\n'.join(line[4:] for line in audit.splitlines()))
# Record closure and variant in every row.
src=src.replace('row=dict(seed=seed,mode=mode,','row=dict(variant=a.variant,closure=closure,seed=seed,mode=mode,')
# Optional refit after a fixed number of updates, training observations only.
anchor='        if step%5 and step!=a.steps:continue'
assert src.count(anchor)==1
src=src.replace(anchor,'''        if a.variant=='refit10' and step==10:
            t=time.perf_counter()
            with torch.no_grad():
                hh=m(inputs(rows),True)[-1][:,-1]
                hh=torch.cat([hh,torch.ones(len(hh),1)],1)
                yy=F.one_hot(targets(rows),128).float()*4
                ww=torch.linalg.solve(hh.T@hh+.1*torch.eye(hh.shape[1]),hh.T@yy)
                m.head.weight.copy_(ww[:-1].T);m.head.bias.copy_(ww[-1])
                for param in m.head.parameters():opt.state.pop(param,None)
            train_time+=time.perf_counter()-t
'''+anchor)
ns=dict(vars(base));exec(compile(src,'<e16>','exec'),ns);run=ns['run']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--seeds',type=int,default=5)
    p.add_argument('--seed-start',type=int,default=30)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--output',default='e16.jsonl')
    a=p.parse_args();torch.set_num_threads(a.threads);open(a.output,'w').close()
    configs=[('random','baseline'),('full','baseline'),('full','residual'),('full','balanced'),('full','refit10')]
    results={}
    for i,s in enumerate(range(a.seed_start,a.seed_start+a.seeds)):
        for mode,variant in configs[i%len(configs):]+configs[:i%len(configs)]:
            a.variant=variant;results[s,mode,variant]=run(s,mode,a)
    for mode,variant in configs:
        rs=[results[s,mode,variant] for s in range(a.seed_start,a.seed_start+a.seeds)]
        print('SUMMARY',mode,variant,'initial', {k:statistics.mean(r['initial'][k] for r in rs) for k in rs[0]['initial']},'final_test',statistics.mean(r['test'] for r in rs),'final_analogy',statistics.mean(r['analogy'] for r in rs),'closure',[r['closure'] for r in rs],flush=True)
        for key in ['prediction','joint']:
            hs=[r['hits'][key] for r in rs if key in r['hits']]
            print(key,'reached',len(hs),'/',len(rs),'steps',statistics.mean(h['step'] for h in hs) if hs else None,'compute',statistics.mean(h['compute_seconds'] for h in hs) if hs else None,flush=True)
    for _,variant in configs[2:]:
        pairs=[(results[s,'full','baseline'],results[s,'full',variant]) for s in range(a.seed_start,a.seed_start+a.seeds)]
        ok=all('joint' in b['hits'] and 'joint' in c['hits'] and c['test']>=b['test'] and c['analogy']>=b['analogy'] for b,c in pairs)
        if ok:
            bt=[b['hits']['joint']['compute_seconds'] for b,c in pairs];ct=[c['hits']['joint']['compute_seconds'] for b,c in pairs]
            print('PAIRED',variant,'speedup',sum(bt)/sum(ct),'wins',sum(c<b for b,c in zip(bt,ct)),flush=True)
            ok=sum(ct)<=.95*sum(bt) and sum(c<b for b,c in zip(bt,ct))>=.8*len(bt)
        print('PROMOTION',variant,'candidate' if ok else 'retain_full_baseline',flush=True)
