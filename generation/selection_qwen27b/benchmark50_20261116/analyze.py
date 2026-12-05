"""Summaries can be regenerated during or after the run; stdlib only."""
from pathlib import Path
import sys
import collections
import itertools
import json
import math
import re
import statistics as st

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generation.score_csv import GROUP_SCORES, MATRIX, TRIALS, input_path, matrix_rows, read_rows, write_rows

p=Path(__file__).resolve().parent
names=['bf16','fp8','nvfp4'];budgets=[256,512,1024]
keys=['overall','information','disease_specificity','clarity','completeness','interaction','standalone']
samples=[json.loads(x) for x in (p/'samples_50.jsonl').read_text().splitlines()]
ids=[r['source_uid'] for r in samples]
def readlines(f):
    if not f.exists():return []
    rs=[]
    for line in f.read_text().splitlines():
        try:rs.append(json.loads(line))
        except json.JSONDecodeError:pass # an active writer may have an incomplete last line
    return rs
def ranks(xs):
    order=sorted(range(len(xs)),key=lambda i:xs[i]);rs=[0.]*len(xs);i=0
    while i<len(xs):
        j=i+1
        while j<len(xs) and xs[order[j]]==xs[order[i]]:j+=1
        for k in range(i,j):rs[order[k]]=(i+j-1)/2+1
        i=j
    return rs
def spearman(xs,ys):
    if len(xs)<2:return None
    x=ranks(xs);y=ranks(ys);mx=st.mean(x);my=st.mean(y)
    den=math.sqrt(sum((v-mx)**2 for v in x)*sum((v-my)**2 for v in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/den if den else None
def passes(s):
    return s['overall']>=4 and s['clarity']>=4 and s['completeness']>=4 and s['standalone']>=4 and s['information']>=3 and s['interaction']>=3
records={};attempts={};groups={};summary={'groups':{},'memory':{},'comparisons':[],'seed_sensitivity':{},'phase_throughput':{}}
for name in names:
    result_path = input_path(p / (name + '_results.csv'))
    attempts[name] = list(read_rows(result_path, TRIALS, follow=True)) if result_path.exists() else []
    records[name]={(r['source_uid'],r['budget'],r['repeat']):r for r in attempts[name] if 'scores' in r and 'error' not in r}
    for budget in budgets:
        rs=[r for (uid,b,rep),r in records[name].items() if b==budget and rep==0]
        group=f'{name}_{budget}';groups[group]={r['source_uid']:r for r in rs}
        failures=[r for r in attempts[name] if r['budget']==budget and r['repeat']==0 and 'error' in r]
        item={'precision':name,'budget':budget,'valid':len(rs),'expected':50,'failed_attempts':len(failures)}
        if rs:
            item.update(median_seconds=st.median(r['seconds'] for r in rs),mean_completion_tokens=st.mean(r['usage']['completion_tokens'] for r in rs),mean_reasoning_tokens=st.mean(r.get('reasoning_tokens_measured',0) for r in rs),median_reasoning_tokens=st.median(r.get('reasoning_tokens_measured',0) for r in rs),near_budget_fraction=sum(r.get('reasoning_tokens_measured',0)>=budget-4 for r in rs)/len(rs),median_effective_output_tokens_s=st.median(r['usage']['completion_tokens']/r['seconds'] for r in rs),overall_distribution=dict(sorted(collections.Counter(r['scores']['overall'] for r in rs).items())),passes_provisional_quality_floor=sum(passes(r['scores']) for r in rs),mean_scores={k:st.mean(r['scores'][k] for r in rs) for k in keys})
        item['passing_case_ids']=[r['source_uid'] for r in rs if passes(r['scores'])]
        summary['groups'][group]=item
    valid=list(records[name].values())
    if valid:
        span=max(r['end_time'] for r in valid)-min(r['start_time'] for r in valid)
        summary['phase_throughput'][name]={'valid_calls':len(valid),'wall_seconds':span,'aggregate_completion_tokens_s':sum(r['usage']['completion_tokens'] for r in valid)/span}
    mem=[r for r in readlines(p/(name+'_memory.jsonl')) if r.get('stage')=='benchmark']
    log=p/(name+'_vllm.log')
    if mem:
        item={'max_system_used_GiB':max(r['MemTotal']-r['MemAvailable'] for r in mem)/2**30,'min_available_GiB':min(r['MemAvailable'] for r in mem)/2**30,'swap_growth_MiB':(mem[0]['SwapFree']-mem[-1]['SwapFree'])/2**20}
        if log.exists():
            text=log.read_text(errors='replace');match=re.search(r'Model loading took ([0-9.]+) GiB',text)
            if match:item['loaded_weights_GiB']=float(match[1])
            item['linear_kernel_lines']=list(dict.fromkeys(l for l in text.splitlines() if ('Selected ' in l or 'Using ' in l) and ('Kernel' in l or 'GEMM' in l)))
        summary['memory'][name]=item
    repeats=[]
    for (uid,b,rep),r in records[name].items():
        base=records[name].get((uid,b,0))
        if rep==1 and base:repeats.append((base,r))
    if repeats:
        summary['seed_sensitivity'][name]={'pairs':len(repeats),'overall_agreement':st.mean(a['scores']['overall']==b['scores']['overall'] for a,b in repeats),'all_dimensions_mae':st.mean(abs(a['scores'][k]-b['scores'][k]) for a,b in repeats for k in keys),'max_difference':max(abs(a['scores'][k]-b['scores'][k]) for a,b in repeats for k in keys),'changed':[{'source_uid':a['source_uid'],'seed42':a['scores'],'seed43':b['scores']} for a,b in repeats if a['scores']!=b['scores']]}
def compare(ga,gb,kind):
    aa=groups[ga];bb=groups[gb];common=[uid for uid in ids if uid in aa and uid in bb]
    if not common:return
    assert all(aa[uid]['input_tokens']==bb[uid]['input_tokens'] for uid in common)
    pairs=[(aa[uid],bb[uid]) for uid in common]
    summary['comparisons'].append({'a':ga,'b':gb,'kind':kind,'pairs':len(pairs),'overall_agreement':st.mean(a['scores']['overall']==b['scores']['overall'] for a,b in pairs),'overall_mae':st.mean(abs(a['scores']['overall']-b['scores']['overall']) for a,b in pairs),'all_dimensions_mae':st.mean(abs(a['scores'][k]-b['scores'][k]) for a,b in pairs for k in keys),'max_difference':max(abs(a['scores'][k]-b['scores'][k]) for a,b in pairs for k in keys),'spearman_overall':spearman([a['scores']['overall'] for a,b in pairs],[b['scores']['overall'] for a,b in pairs]),'a_over_b_median_latency_ratio':st.median(a['seconds']/b['seconds'] for a,b in pairs),'quality_floor_decision_flips':[a['source_uid'] for a,b in pairs if passes(a['scores'])!=passes(b['scores'])],'overall_changes_ge2':[{'source_uid':a['source_uid'],'a':a['scores']['overall'],'b':b['scores']['overall']} for a,b in pairs if abs(a['scores']['overall']-b['scores']['overall'])>=2]})
    item=summary['comparisons'][-1]
    item['mean_signed_b_minus_a']={k:st.mean(b['scores'][k]-a['scores'][k] for a,b in pairs) for k in keys}
    item['item_mae']={k:st.mean(abs(b['scores'][k]-a['scores'][k]) for a,b in pairs) for k in keys}
    item['item_agreement']={k:st.mean(b['scores'][k]==a['scores'][k] for a,b in pairs) for k in keys}
    natural=[(a,b) for a,b in pairs if a.get('reasoning_tokens_measured',0)<a['budget']-4 and b.get('reasoning_tokens_measured',0)<b['budget']-4]
    item['both_below_budget_pairs']=len(natural)
    item['both_below_budget_overall_agreement']=st.mean(a['scores']['overall']==b['scores']['overall'] for a,b in natural) if natural else None
    aset={a['source_uid'] for a,b in pairs if passes(a['scores'])};bset={b['source_uid'] for a,b in pairs if passes(b['scores'])}
    item['quality_floor_sets']={'a_count':len(aset),'b_count':len(bset),'intersection_count':len(aset&bset),'union_count':len(aset|bset),'jaccard':len(aset&bset)/len(aset|bset) if aset|bset else None,'shared_ids':sorted(aset&bset)}
for budget in budgets:
    for a,b in itertools.combinations(names,2):compare(f'{a}_{budget}',f'{b}_{budget}','precision')
for name in names:
    for a,b in itertools.combinations(budgets,2):compare(f'{name}_{a}',f'{name}_{b}','budget')
summary['valid_main']=sum(len(g) for g in groups.values())
summary['valid_repeats']=sum(sum(rep==1 for uid,b,rep in rs) for rs in records.values())
summary['complete']=summary['valid_main']==450 and summary['valid_repeats']==15
(p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
matrix=[]
for i,row in enumerate(samples,1):
    scores={g:rs[row['source_uid']]['scores'] for g,rs in groups.items() if row['source_uid'] in rs}
    item={'sample_number':i,'source_uid':row['source_uid'],'first_patient':row['raw_turns'][0]['text'],'scores':scores}
    if scores:
        item['overall_range']=max(s['overall'] for s in scores.values())-min(s['overall'] for s in scores.values())
        item['sum_dimension_ranges']=sum(max(s[k] for s in scores.values())-min(s[k] for s in scores.values()) for k in keys)
    matrix.append(item)
conditions=[f'{n}_{b}' for n in names for b in budgets]
write_rows(p / 'scores_matrix.csv', MATRIX, matrix_rows(matrix, conditions))
lines=['# 50条总分矩阵','完整单项分见scores_matrix.csv。缺项表示该组尚未完成；粗粒度总分的并列名次较多。','', '|序号|source_uid|主诉|'+ '|'.join(conditions)+'|','|---|---|---|'+ '|'.join(['---:']*9)+'|']
for r in matrix:lines.append('|'+ '|'.join([str(r['sample_number']),r['source_uid'],r['first_patient'].replace('|','/').replace('\n',' ')[:35]]+[str(r['scores'][g]['overall']) if g in r['scores'] else '—' for g in conditions])+'|')
(p/'scores_matrix.md').write_text('\n'.join(lines)+'\n')
review=sorted([r for r in matrix if r.get('scores')],key=lambda r:(r['overall_range'],r['sum_dimension_ranges']),reverse=True)[:12]
lookup={r['source_uid']:r for r in samples};reviewlines=['# 分歧较大的12例','按总分跨度、单项跨度排序。包括精度差异和预算差异，需结合summary中的配对比较解释。']
for r in review:
    reviewlines.extend(['',f'## 样本{r["sample_number"]:02d} {r["source_uid"]}',json.dumps(r['scores'],ensure_ascii=False),''])
    reviewlines.extend(t['speaker']+'：'+t['text']+'  ' for t in lookup[r['source_uid']]['raw_turns'])
(p/'disagreement_review.md').write_text('\n'.join(reviewlines)+'\n')
write_rows(p / 'scores_only.csv', GROUP_SCORES,
           ({'condition': group, 'source_uid': uid, 'scores': row['scores']}
            for group, trials in groups.items() for uid, row in trials.items()))
lines=['# 性能与预算统计',f'主调用完成 {summary["valid_main"]}/450，重复调用完成 {summary["valid_repeats"]}/15。','', '|精度|思考预算|完成|中位耗时秒|平均思考tokens|接近预算上限比例|暂定质量门槛入围数|','|---|---:|---:|---:|---:|---:|---:|']
for item in summary['groups'].values():
    lines.append('|'+ '|'.join([item['precision'],str(item['budget']),str(item['valid']),f'{item["median_seconds"]:.2f}' if item['valid'] else '—',f'{item["mean_reasoning_tokens"]:.1f}' if item['valid'] else '—',f'{item["near_budget_fraction"]:.0%}' if item['valid'] else '—',str(item.get('passes_provisional_quality_floor','—'))])+'|')
lines+=['','预算均为low effort；总生成上限=思考预算+256。接近预算上限按返回reasoning重新分词后≥预算−4估计；不等于精确服务端计数。门槛为overall/clarity/completeness/standalone≥4、information/interaction≥3，仅用于比较决策变化，未当作人工金标准。']
(p/'performance.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'complete':summary['complete'],'valid_main':summary['valid_main'],'valid_repeats':summary['valid_repeats'],'groups':{g:{k:v for k,v in x.items() if k in ['valid','median_seconds','mean_reasoning_tokens','near_budget_fraction','failed_attempts']} for g,x in summary['groups'].items()}},ensure_ascii=False),flush=True)
