import json
from pathlib import Path
import sys
import statistics

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generation.score_csv import TRIALS, TRIAL_SCORES, read_rows, write_rows

p=Path(__file__).resolve().parent/'fp8_comparison'
data={name:list(read_rows(p / (name + '_thinking.csv'), TRIALS)) for name in ['bf16','fp8']}
summary={}
for name,rs in data.items():
    summary[name]={}
    for mode in sorted({r['mode'] for r in rs}):
        calls=[r for r in rs if r['mode']==mode]
        ok=[r for r in calls if 'scores' in r and 'error' not in r]
        item={'calls':len(calls),'valid':len(ok),'errors':[r.get('error') for r in calls if 'error' in r]}
        if ok:
            item.update(median_seconds=statistics.median(r['seconds'] for r in ok),mean_completion_tokens=statistics.mean(r['usage']['completion_tokens'] for r in ok),mean_reasoning_tokens=statistics.mean(r.get('reasoning_tokens_measured',0) for r in ok),median_effective_output_tokens_per_second=statistics.median(r['usage']['completion_tokens']/r['seconds'] for r in ok))
        summary[name][mode]=item
    mf=p/(name+'_memory.jsonl')
    if mf.exists():
        mem=[json.loads(x) for x in mf.read_text().splitlines()]
        summary[name]['memory']={'min_available_GiB':min(r['MemAvailable'] for r in mem)/2**30,'max_system_used_GiB':max(r['MemTotal']-r['MemAvailable'] for r in mem)/2**30,'swap_growth_MiB':(mem[0]['SwapFree']-mem[-1]['SwapFree'])/2**20}
b={r['source_uid']:r for r in data['bf16'] if 'scores' in r and 'error' not in r and r['mode']=='low512'}
f={r['source_uid']:r for r in data['fp8'] if 'scores' in r and 'error' not in r and r['mode']=='low512'}
paired=[]
for uid in b.keys() & f.keys():
    assert b[uid]['input_tokens']==f[uid]['input_tokens']
    delta={k:f[uid]['scores'][k]-b[uid]['scores'][k] for k in b[uid]['scores']}
    paired.append({'source_uid':uid,'bf16':b[uid]['scores'],'fp8':f[uid]['scores'],'delta':delta,'latency_ratio_bf16_over_fp8':b[uid]['seconds']/f[uid]['seconds']})
summary['paired']=paired
if paired:
    summary['paired_overall_agreement']=sum(r['delta']['overall']==0 for r in paired)/len(paired)
    summary['paired_all_dimensions_mae']=statistics.mean(abs(v) for r in paired for v in r['delta'].values())
    summary['paired_max_absolute_difference']=max(abs(v) for r in paired for v in r['delta'].values())
    summary['paired_median_latency_ratio']=statistics.median(r['latency_ratio_bf16_over_fp8'] for r in paired)
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
for mode in ['low512','medium1024']:
    scores = {r['source_uid']: r['scores'] for r in data['fp8']
              if r['mode'] == mode and 'scores' in r and 'error' not in r}
    write_rows(p / f'scores_fp8_{mode}.csv', TRIAL_SCORES,
               ({'source_uid': uid, 'scores': values} for uid, values in scores.items()))
print(json.dumps(summary,ensure_ascii=False,indent=2))
