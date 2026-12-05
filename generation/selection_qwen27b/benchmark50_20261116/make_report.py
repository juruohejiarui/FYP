"""Produce the final numerical report only after all conditions are complete."""
from pathlib import Path
import json

p=Path(__file__).resolve().parent
s=json.loads((p/'summary.json').read_text());assert s['complete']
names=['bf16','fp8','nvfp4'];budgets=[256,512,1024]
manifest=json.loads((p/'sample_manifest.json').read_text());index={r['source_uid']:r['sample_number'] for r in manifest['samples']}
def nums(ids):return '、'.join(f'{index[x]:02d}' for x in sorted(ids,key=lambda x:index[x])) or '无'
def pct(v):return '—' if v is None else f'{v:.0%}'
def table(headers,rows):
    return ['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows]
lines=['# 50条 × BF16/FP8/NVFP4 × thinking预算 对比报告','',
'2026-11-16。全部450次主调用和15次seed敏感度调用已完成；主调用与重复调用分别统计。每条件50条固定病例，三精度逐条输入token ID一致。原文见[samples_50.md](samples_50.md)，来源/hash清单见[sample_manifest.json](sample_manifest.json)。',
'', '## 实验设置', '',
'A/B/C=17/17/16，来源内按长度三分位分层，排除上一轮10例及规范化重复，种子20261116。此分层样本用于配对比较，不用于直接估计全库入围比例。',
'', '三个thinking预算为256、512、1024，effort统一low，max_tokens=预算+256；全部开启thinking。32k上下文、8并发、4096分块prefill、24GiB BF16 KV缓存、共同chat template、相同few-shot、相同JSON schema、temperature=0.6、top_p=0.95、top_k=20。seed42为主试验，固定5例用seed43重复512。每模型8次非思考预热不计入结果。',
'', 'NVFP4使用已下载的NVIDIA ModelOpt混合NVFP4/FP8版本，producer=0.47.0.dev80+g913f5e224；不是均匀4-bit。模型路径、文件头/长度检查、模型配置与冻结文件hash见[experiment_manifest.json](experiment_manifest.json)。本轮不修改模型或原始对话。',
'', '## 速度与实际思考量', '',
'单请求耗时包含输入、API和生成。三预算打乱顺序，全部精度使用相同任务顺序；不要将本轮8并发与上一轮4并发直接计算加速比。接近上限按返回reasoning重新分词后≥预算−4估计。']
rows=[]
for n in names:
    for b in budgets:
        g=s['groups'][f'{n}_{b}'];rows.append([n.upper(),b,g['valid'],f'{g["median_seconds"]:.2f}',f'{g["mean_reasoning_tokens"]:.1f}',pct(g['near_budget_fraction']),g['failed_attempts']])
lines+=['']+table(['精度','思考上限','有效主调用','中位耗时秒','平均实际思考tokens','接近上限比例','失败尝试'],rows)
lines+=['','512→1024的实际变化：']
for n in names:
    a=s['groups'][f'{n}_512'];b=s['groups'][f'{n}_1024']
    lines.append(f'- {n.upper()}：中位耗时 {a["median_seconds"]:.2f}→{b["median_seconds"]:.2f}秒（{b["median_seconds"]/a["median_seconds"]-1:+.1%}）；平均思考 {a["mean_reasoning_tokens"]:.1f}→{b["mean_reasoning_tokens"]:.1f} tokens。')
lines+=['','## 同预算的精度差异','','一致性衡量输出稳定性，不是医学准确率。总分与单项为1–5粗档；并列名次采用平均秩计算Spearman。','']
rows=[]
for r in s['comparisons']:
    if r['kind']!='precision':continue
    rows.append([r['a'],r['b'],pct(r['overall_agreement']),f'{r["all_dimensions_mae"]:.3f}',r['max_difference'],'—' if r['spearman_overall'] is None else f'{r["spearman_overall"]:.3f}',f'{r["a_over_b_median_latency_ratio"]:.2f}'])
lines+=table(['条件A','条件B','总分相同','七项平均绝对差','最大单项差','总分秩相关','A耗时/B耗时配对中位数'],rows)
lines+=['','## 同精度的预算差异','']
rows=[]
for r in s['comparisons']:
    if r['kind']=='budget':rows.append([r['a'],r['b'],pct(r['overall_agreement']),f'{r["all_dimensions_mae"]:.3f}',r['max_difference'],len(r['quality_floor_decision_flips']),r['both_below_budget_pairs'],pct(r['both_below_budget_overall_agreement'])])
lines+=table(['条件A','条件B','总分相同','七项平均绝对差','最大单项差','入围判断变化数','两边均未接近上限例数','该子集总分相同'],rows)
lines+=['','同输入和seed并不能消除浮点、批处理路径与采样微小变化；若两次均未接近上限而评分仍不同，不能把差异全部归因于截断。seed敏感度结果见后表。',
'','## 临时入围门槛的敏感度','','这里仅用整体、清晰度、完整度、独立性≥4，信息和互动≥3，观察配置是否改变筛选决定。它不是已确定的最终1k标准。','']
lines+=table(['精度','预算256入围','预算512入围','预算1024入围'],[[n.upper()]+[s['groups'][f'{n}_{b}']['passes_provisional_quality_floor'] for b in budgets] for n in names])
rows=[]
for r in s['comparisons']:
    if r['kind']!='precision':continue
    q=r['quality_floor_sets'];rows.append([r['a'],r['b'],q['a_count'],q['b_count'],q['intersection_count'],pct(q['jaccard']),nums(r['quality_floor_decision_flips'])])
lines+=['']+table(['条件A','条件B','A入围','B入围','共同入围','入围Jaccard','判断变化的样本号'],rows)
candidate_sets={}
for b in budgets:
    sets=[set(s['groups'][f'{n}_{b}']['passing_case_ids']) for n in names]
    union=set.union(*sets);shared=set.intersection(*sets);majority={u for u in union if sum(u in x for x in sets)>=2}
    candidate_sets[str(b)]={'union_ids':sorted(union),'unanimous_ids':sorted(shared),'majority_ids':sorted(majority)}
    lines.append(f'\n预算{b}：三模型一致入围样本 {nums(shared)}；至少两模型入围 {nums(majority)}；任一模型入围的并集 {nums(union)}。')
(p/'candidate_sets.json').write_text(json.dumps(candidate_sets,ensure_ascii=False,indent=2))
lines+=['','## 更换seed的5例敏感度','','每个精度固定复测样本01、11、21、31、41，预算512。样本数为5，反映这些病例的seed敏感度，不应当作全库误差率。','']
lines+=table(['精度','重复对数','总分相同','七项平均绝对差','最大单项差'],[[n.upper(),s['seed_sensitivity'][n]['pairs'],pct(s['seed_sensitivity'][n]['overall_agreement']),f'{s["seed_sensitivity"][n]["all_dimensions_mae"]:.3f}',s['seed_sensitivity'][n]['max_difference']] for n in names])
lines+=['','## 统一内存与实际内核','','运行期间每2秒采样，使用MemTotal−MemAvailable作为系统总占用，包含系统/CPU/API进程；不能当作独立显存占用。权重为vLLM加载日志实测。','']
lines+=table(['精度','加载权重GiB','推理期系统最高占用GiB','最低可用GiB','swap增长MiB'],[[n.upper(),s['memory'][n]['loaded_weights_GiB'],f'{s["memory"][n]["max_system_used_GiB"]:.2f}',f'{s["memory"][n]["min_available_GiB"]:.2f}',f'{s["memory"][n]["swap_growth_MiB"]:.2f}'] for n in names])
for n in names:lines.append('\n'+n.upper()+'：'+'；'.join(s['memory'][n]['linear_kernel_lines']))
lines+=['','## 查看全部50例','','- [50×9总分矩阵](scores_matrix.md)与[全部单项分](scores_matrix.csv)。','- [仅分数 CSV](scores_only.csv)。','- [分歧较大的12例原文与各条件分数](disagreement_review.md)。','- [结果产生前的50例人工内容观察](human_observations.md)。','- [机器可读统计与配对明细](summary.json)。','', '![预算、耗时与内存](budget_performance.png)','','![总分一致率](overall_agreement.png)','','![50例评分热图](scores_heatmap.png)','']
(p/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
print('Saved final report and candidate sets')
