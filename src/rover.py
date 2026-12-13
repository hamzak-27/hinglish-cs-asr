# usage (from src/): python rover.py <output tag> <run1> <run2> ...   writes ../results/{blind,test}/<tag>__hi.jsonl
# word voting (ROVER-style): MBR-pick a backbone hypothesis, align the others to it, majority vote per slot
import json, sys
from collections import Counter
import jiwer
def load(p): return {j['id']:j for j in map(json.loads,open(p,encoding='utf-8'))}
def dist(a,b):
    if not a or not b: return max(len(a),len(b))
    o=jiwer.process_words(' '.join(a),' '.join(b)); return o.substitutions+o.deletions+o.insertions
def vote(hyps):
    bi=min(range(len(hyps)),key=lambda i:(sum(dist(hyps[i],h) for h in hyps),i)); B=hyps[bi]
    if not B: return B
    slots=[Counter({w:1.01}) for w in B]; gaps=[Counter() for _ in range(len(B)+1)]  # 1.01: backbone wins ties
    for i,h in enumerate(hyps):
        if i==bi: continue
        if not h:
            for s in slots: s['']+=1
            continue
        for c in jiwer.process_words(' '.join(B),' '.join(h)).alignments[0]:
            r=range(c.ref_start_idx,c.ref_end_idx); q=h[c.hyp_start_idx:c.hyp_end_idx]
            if c.type=='delete':
                for k in r: slots[k]['']+=1
            elif c.type=='insert': gaps[c.ref_start_idx][' '.join(q)]+=1
            else:
                for k,w in zip(r,q): slots[k][w]+=1
    out=[]
    for k in range(len(B)+1):
        if gaps[k]:
            w,n=gaps[k].most_common(1)[0]
            if n>len(hyps)/2: out+=w.split()
        if k<len(B):
            w=slots[k].most_common(1)[0][0]
            if w: out.append(w)
    return out
tag,runs=sys.argv[1],sys.argv[2:]
for split in ['blind','test']:
    R=[load(f'../results/{split}/{r}__hi.jsonl') for r in runs]
    with open(f'../results/{split}/{tag}__hi.jsonl','w',encoding='utf-8') as f:
        for i,j in R[0].items():
            f.write(json.dumps({**j,'hyp':' '.join(vote([x[i]['hyp'].split() for x in R])),'sec':sum(x[i]['sec'] for x in R)},ensure_ascii=False)+'\n')
