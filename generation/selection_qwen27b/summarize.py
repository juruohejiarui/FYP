"""Summarize successful pilot calls, retaining scores only in separate artifacts."""
import collections
import json
from pathlib import Path
import sys
import statistics

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generation.score_csv import TRIALS, TRIAL_SCORES, read_rows, write_rows

p=Path(__file__).resolve().parent
rows=list(read_rows(p / 'pilot_results.csv', TRIALS))
groups=collections.defaultdict(list)
for r in rows:
    groups[(r['mode'],r['fewshot'],r['repeat'])].append(r)
summary=[]
for (mode,fewshot,repeat),rs in groups.items():
    ok=[r for r in rs if 'scores' in r and 'error' not in r]
    item={'mode':mode,'fewshot':fewshot,'repeat':repeat,'calls':len(rs),'valid':len(ok),'errors':[r.get('error') for r in rs if r.get('error')]}
    if ok:
        item.update(median_seconds=round(statistics.median(r['seconds'] for r in ok),2),mean_completion_tokens=round(statistics.mean(r['usage']['completion_tokens'] for r in ok),1),mean_reasoning_tokens=round(statistics.mean(r.get('reasoning_tokens_measured',0) for r in ok),1),max_reasoning_tokens=max(r.get('reasoning_tokens_measured',0) for r in ok))
    summary.append(item)
(p/'pilot_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
samples=[json.loads(x) for x in (p/'samples_10.jsonl').read_text().splitlines()]
lines=['|样本|UID|off|low256|low512|medium1024|fewshot low512|重复 low512|','|---|---|---:|---:|---:|---:|---:|---:|']
for i,s in enumerate(samples,1):
    values=[]
    for mode,fs,rep in [('off',False,0),('low256',False,0),('low512',False,0),('medium1024',False,0),('low512',True,0),('low512',False,1)]:
        matches=[r for r in rows if r['source_uid']==s['source_uid'] and (r['mode'],r['fewshot'],r['repeat'])==(mode,fs,rep) and 'scores' in r and 'error' not in r]
        values.append(str(matches[-1]['scores']['overall']) if matches else '—')
    lines.append('|'+ '|'.join([str(i),s['source_uid'],*values])+'|')
(p/'pilot_table.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('\n'.join(lines))
for mode in ['off','low256','low512','medium1024']:
    scores={r['source_uid']:r['scores'] for r in rows if r['mode']==mode and not r['fewshot'] and r['repeat']==0 and 'scores' in r and 'error' not in r}
    write_rows(p / f'scores_{mode}.csv', TRIAL_SCORES,
               ({'source_uid': uid, 'scores': values} for uid, values in scores.items()))
