"""Freeze a new, disjoint 50-case benchmark and its scoring implementation."""
from pathlib import Path
import collections
import hashlib
import json
import random
import shutil

root=Path(__file__).resolve().parent
out=root/'benchmark50_20261116'
out.mkdir(exist_ok=True)
if (out/'samples_50.jsonl').exists():
    raise SystemExit('Frozen samples already exist; refusing to replace')
raw=root.parent/'data/raw'
if not raw.exists():raw=root
old=[json.loads(x) for x in (root/'samples_10.jsonl').read_text().splitlines()]
def digest(r):
    return hashlib.sha256(json.dumps([(t['speaker'],''.join(t['text'].split())) for t in r['raw_turns']],ensure_ascii=False).encode()).hexdigest()
excluded={digest(r) for r in old}
oldids={r['source_uid'] for r in old}
seen=set();selected=[];manifest=[];rng=random.Random(20261116)
for name,counts in [('A_initial_best',[6,6,5]),('B_initial_convertible',[6,6,5]),('C_followup_convertible',[5,5,6])]:
    rows=[]
    for line in (raw/(name+'.jsonl')).read_text().splitlines():
        r=json.loads(line);h=digest(r)
        if h in seen:continue
        seen.add(h)
        if h in excluded or r['source_uid'] in oldids:continue
        rows.append(r)
    rows.sort(key=lambda r:(sum(len(t['text']) for t in r['raw_turns']),r['source_uid']))
    for b,n in enumerate(counts):
        pool=rows[len(rows)*b//3:len(rows)*(b+1)//3]
        for r in rng.sample(pool,n):
            selected.append(r)
            manifest.append({'source_uid':r['source_uid'],'source_pool':name,'length_tertile':b+1,'chars':sum(len(t['text']) for t in r['raw_turns']),'content_sha256':digest(r)})
assert len(selected)==50 and len({r['source_uid'] for r in selected})==50
order=list(range(50));rng.shuffle(order)
selected=[selected[i] for i in order];manifest=[manifest[i] for i in order]
for i,m in enumerate(manifest,1):m['sample_number']=i
(out/'samples_50.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
(out/'sample_manifest.json').write_text(json.dumps({'seed':20261116,'excluded_old_10':True,'stratification':'source pool x within-pool character-length tertile; not quality labels','samples':manifest},ensure_ascii=False,indent=2))
lines=['# 新抽样50条原始对话','种子20261116；排除旧10例及其规范化重复；A/B/C=17/17/16。']
for i,r in enumerate(selected,1):
    lines.extend(['',f'## {i:02d} {r["source_uid"]}',f'来源：{manifest[i-1]["source_pool"]}；长度档：{manifest[i-1]["length_tertile"]}；meta：{json.dumps(r.get("meta"),ensure_ascii=False)}',''])
    lines.extend(t['speaker']+'：'+t['text']+'  ' for t in r['raw_turns'])
(out/'samples_50.md').write_text('\n'.join(lines)+'\n')
shutil.copyfile(root/'prompt.txt',out/'prompt.txt')
code=(root/'evaluate.py').read_text()
assert "'low512': 512," in code
code=code.replace("'low512': 512,","'low512': 512, 'low1024': 1024,",1)
(out/'evaluate_frozen.py').write_text(code)
print(json.dumps({'count':50,'source_counts':dict(collections.Counter(m['source_pool'] for m in manifest)),'chars_min':min(m['chars'] for m in manifest),'chars_max':max(m['chars'] for m in manifest),'sample_sha256':hashlib.sha256((out/'samples_50.jsonl').read_bytes()).hexdigest()},ensure_ascii=False))
