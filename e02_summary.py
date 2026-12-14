import json,sys,statistics
from collections import defaultdict
g=defaultdict(list)
with open(sys.argv[1] if len(sys.argv)>1 else 'e02.jsonl') as f:
    for line in f:
        r=json.loads(line)
        g[r['mode'],r['data_seed'],r['weight_seed']].append(r)
for key,rows in sorted(g.items()):
    print('\n',key)
    for r in rows:
        if r is rows[0] or r is rows[-1] or r['step']%2000==0:
            print(f"step={r['step']:6} train={r['train_accuracy']:.1%} test={r['test_accuracy']:.1%} emb_rank={r['embedding_rank']:.2f} harmonic={max(r['harmonic_alignment']):.3f} layer_rank={[round(v,2) for v in r['layer_ranks']]} entropy={[round(v,3) for v in r['attention_entropy']]} norm={r['weight_norm']:.2f}")
    print('final attention ablation drops:',rows[-1].get('attention_ablation_drop'))
print('\nFINAL MEANS (latest available records)')
for mode in sorted({k[0] for k in g}):
    rows=[v[-1] for k,v in g.items() if k[0]==mode]
    print(mode,'runs=',len(rows),'steps=',sorted({r['step'] for r in rows}),'test=',statistics.mean(r['test_accuracy'] for r in rows))
