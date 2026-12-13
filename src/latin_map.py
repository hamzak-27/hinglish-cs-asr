"""Write English words in Latin script (the MUCS blind convention), with a map learned from TRAIN only.

Train references spell the same English word in either script. Where a train hypothesis and its reference disagree only in
script, we learn Devanagari -> Latin; kept if seen >=3 times, dominant, similar-sounding, and Latin is the commoner spelling.
usage (from src/): python latin_map.py ../results/train/d2l.json <run> [<run> ...]   writes <run>_latin__hi.jsonl
needs: indic_transliteration
"""
import json, jiwer, sys
from collections import Counter, defaultdict
from metrics import normalize, script
pair=defaultdict(Counter); refc=Counter()
drop=set(open('../results/train/drop_ids.txt').read().split())
for l in open('../results/train/turbo_r32_e1__hi__b1.jsonl',encoding='utf-8'):
    j=json.loads(l)
    if j['id'] in drop: continue
    r=normalize(j['ref']).split();h=normalize(j['hyp']).split(); refc.update(r)
    if not r or not h: continue
    for c in jiwer.process_words(' '.join(r),' '.join(h)).alignments[0]:
        if c.type!='substitute': continue
        for a,b in zip(r[c.ref_start_idx:c.ref_end_idx],h[c.hyp_start_idx:c.hyp_end_idx]):
            if script(a)+script(b)=='LD': pair[b][a]+=1
            elif script(a)+script(b)=='DL': pair[a][b]+=1
from indic_transliteration import sanscript
from difflib import SequenceMatcher
def sim(d,l):
    t=sanscript.transliterate(d,sanscript.DEVANAGARI,sanscript.ITRANS).lower()
    f=lambda s:''.join(c for c in s if c not in 'aeiou.~^').replace('c','k').replace('ph','f').replace('z','j').replace('w','v')
    return SequenceMatcher(None,f(t),f(l)).ratio()
# native Hindi words that slipped through (removed by reading the train-learned map, not by scoring)
NATIVE=set('तभी आता इनके लेते मोड़ मार्ग नए गई लोगों लोग गहरे आ नाम'.split())
M={}
for d,c in pair.items():
    l,n=c.most_common(1)[0]
    # seen >=3 times, dominant partner, sounds alike, and Latin form at least as common as the Devanagari form in train refs
    if d not in NATIVE and n>=3 and n/sum(c.values())>=.5 and sim(d,l)>=.6 and refc[l]>=refc[d]: M[d]=l
print('map size',len(M))
json.dump(M,open(sys.argv[1],'w',encoding='utf-8'),ensure_ascii=False,indent=0)
import os
for split in ['blind','test']:
  for run in sys.argv[2:]:
    if not os.path.exists(f'../results/{split}/{run}__hi.jsonl'): continue
    rows=[json.loads(l) for l in open(f'../results/{split}/{run}__hi.jsonl',encoding='utf-8')]
    with open(f'../results/{split}/{run}_latin__hi.jsonl','w',encoding='utf-8') as f:
        for j in rows:
            f.write(json.dumps({**j,'hyp':' '.join(M.get(w.strip('।,.?'),w) for w in j['hyp'].split())},ensure_ascii=False)+'\n')
