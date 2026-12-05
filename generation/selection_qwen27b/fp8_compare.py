"""Matched BF16/FP8 thinking test; uses existing scoring prompt unchanged."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import time
import threading
# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generation.score_csv import TRIALS, ScoreWriter, input_path, read_rows, write_rows
from generation.scoring_progress import scoring_progress

from evaluate import score, post

p=Path(__file__).resolve().parent
a=argparse.ArgumentParser();a.add_argument('precision',choices=['bf16','fp8']);args=a.parse_args()
out=p/'fp8_comparison';out.mkdir(exist_ok=True)
rows=[json.loads(x) for x in (p/'samples_10.jsonl').read_text().splitlines()]
base='http://127.0.0.1:19198'
jobs=[(rows[i],'low512') for i in [1,4,5,8]] if args.precision=='bf16' else [(r,'low512') for r in rows]+[(rows[i],'medium1024') for i in [1,4,5,8]]
def call(r,mode):
    result=score(base,r,mode,True,0,True)
    result.update(precision=args.precision,prompt_sha256=hashlib.sha256((p/'prompt.txt').read_bytes()).hexdigest())
    return result
path=out/(args.precision+'_thinking.csv')
done=set()
previous = list(read_rows(path, TRIALS, repair=True)) if input_path(path).exists() else []
if not path.exists():
    write_rows(path, TRIALS, previous)
for r in previous:
    if 'scores' in r and 'error' not in r:done.add((r['source_uid'],r['mode']))
jobs=[j for j in jobs if (j[0]['source_uid'],j[1]) not in done]
stop=threading.Event()
def monitor():
    with (out/(args.precision+'_memory.jsonl')).open('a') as f:
        while not stop.is_set():
            mem={}
            for line in Path('/proc/meminfo').read_text().splitlines():
                k,v=line.split(':',1)
                if k in ['MemTotal','MemAvailable','SwapTotal','SwapFree']:
                    mem[k]=int(v.split()[0])*1024
            mem['timestamp']=time.time();f.write(json.dumps(mem)+'\n');f.flush()
            stop.wait(1)
thread=threading.Thread(target=monitor,daemon=True);thread.start()
with (path.open('a', encoding='utf-8', newline='') as f,
      concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
      scoring_progress(out / 'tensorboard' / args.precision, total=len(done) + len(jobs),
                       initial=len(done)) as (_, record)):
    output = ScoreWriter(f, TRIALS)
    for future in concurrent.futures.as_completed([pool.submit(call,*j) for j in jobs]):
        r=future.result();output.write(r);f.flush()
        record(r)
        print(json.dumps({k:v for k,v in r.items() if k not in ['content','usage']},ensure_ascii=False),flush=True)
stop.set();thread.join()
