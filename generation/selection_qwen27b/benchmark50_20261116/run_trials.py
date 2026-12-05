"""155 resumable calls per precision; scalar scores only, no stored CoT."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import random
import threading
import time
import urllib.request
# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generation.score_csv import TRIALS, TRIAL_SCORES, ScoreWriter, input_path, read_rows, write_rows
from generation.scoring_progress import scoring_progress

from evaluate_frozen import score, score_columns

p=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('precision',choices=['bf16','fp8','nvfp4']);parser.add_argument('--workers',type=int,default=8);a=parser.parse_args()
rows=[json.loads(x) for x in (p/'samples_50.jsonl').read_text().splitlines()]
base='http://127.0.0.1:19198'
with urllib.request.urlopen(base+'/v1/models') as f:models=json.load(f)
expected={'bf16':'Qwen3.8-27B','fp8':'Qwen3.8-27B-FP8','nvfp4':'Qwen3.8-27B-NVFP4'}[a.precision]
assert Path(models['data'][0]['root']).name==expected,models
jobs=[(r,'low'+str(budget),0) for r in rows for budget in [256,512,1024]]
jobs.extend((rows[i],'low512',1) for i in [0,10,20,30,40])
random.Random(20261116).shuffle(jobs)
result_path=p/(a.precision+'_results.csv')
done=set()
previous = list(read_rows(result_path, TRIALS, repair=True)) if input_path(result_path).exists() else []
if not result_path.exists():
    write_rows(result_path, TRIALS, previous)
for r in previous:
    if 'scores' in r and 'error' not in r:done.add((r['source_uid'],r['mode'],r['repeat']))
jobs=[j for j in jobs if (j[0]['source_uid'],j[1],j[2]) not in done]
stop=threading.Event();stage={'value':'warmup'}
def monitor():
    with (p/(a.precision+'_memory.jsonl')).open('a') as f:
        while not stop.is_set():
            m={'timestamp':time.time(),'stage':stage['value']}
            for line in Path('/proc/meminfo').read_text().splitlines():
                k,v=line.split(':',1)
                if k in ['MemTotal','MemAvailable','SwapTotal','SwapFree']:m[k]=int(v.split()[0])*1024
            f.write(json.dumps(m)+'\n');f.flush();stop.wait(2)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
prompt_hash=hashlib.sha256((p/'prompt.txt').read_bytes()).hexdigest()
def call(job):
    row,mode,repeat=job
    started=time.time();r=score(base,row,mode,True,repeat,True)
    r.update(precision=a.precision,start_time=started,end_time=time.time(),sample_number=next(i for i,x in enumerate(rows,1) if x['source_uid']==row['source_uid']),prompt_sha256=prompt_hash,budget=int(mode[3:]),effort='low',seed=42+repeat)
    return r
try:
    # Warm request shapes and JSON grammar before measuring. Not benchmark trials.
    metrics = p / 'tensorboard' / a.precision
    warmup_rows = rows[:a.workers]
    with (concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool,
          scoring_progress(metrics / 'warmup', total=len(warmup_rows), desc='预热') as (_, record)):
        warm = []
        for row in pool.map(lambda r: score(base, r, 'off', True, 0, True), warmup_rows):
            warm.append(row)
            record(row)
    write_rows(p / (a.precision + '_warmup.csv'), TRIALS, warm)
    assert all('scores' in r and 'error' not in r for r in warm),'Warmup failed'
    stage['value']='benchmark'
    scores_path = p / (a.precision + '_scores.csv')
    write_rows(scores_path, TRIAL_SCORES, (score_columns(r) for r in previous
               if 'scores' in r and 'error' not in r))
    with (result_path.open('a', encoding='utf-8', newline='') as f,
          scores_path.open('a', encoding='utf-8', newline='') as sf,
          concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool,
          scoring_progress(metrics / 'trials', total=len(done) + len(jobs), initial=len(done)) as (_, record)):
        details = ScoreWriter(f, TRIALS)
        scores = ScoreWriter(sf, TRIAL_SCORES)
        for future in concurrent.futures.as_completed([pool.submit(call, j) for j in jobs]):
            r = future.result()
            details.write(r)
            f.flush()
            if 'scores' in r and 'error' not in r:
                scores.write(score_columns(r))
                sf.flush()
            record(r)
            print(json.dumps({k:v for k,v in r.items() if k not in ['content','usage']},ensure_ascii=False),flush=True)
finally:
    stop.set();thread.join()
allrows=read_rows(result_path, TRIALS)
ok={(r['source_uid'],r['mode'],r['repeat']) for r in allrows if 'scores' in r and 'error' not in r}
print(json.dumps({'precision':a.precision,'valid_unique':len(ok),'expected':155}),flush=True)
if len(ok)!=155:raise SystemExit('Incomplete run: rerun to retry failed calls')
