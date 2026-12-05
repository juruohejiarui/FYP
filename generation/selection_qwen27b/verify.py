"""Validate strict final-only scores, few-shot off, and one 28k context request."""
import concurrent.futures
import json
from pathlib import Path
import sys
import time
from transformers import AutoTokenizer
# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from generation.score_csv import TRIALS, ScoreWriter
from generation.scoring_progress import scoring_progress

from evaluate import score, post

p=Path(__file__).resolve().parent
base='http://127.0.0.1:19198'
rows=[json.loads(x) for x in (p/'samples_10.jsonl').read_text().splitlines()]
out=p/'validation_32k.csv'
jobs=[(r,'off',True) for r in rows]+[(rows[4],'low512',True)]
with (out.open('w', encoding='utf-8', newline='') as f,
      concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
      scoring_progress(p / 'tensorboard' / out.stem, total=len(jobs) + 1, desc='验证') as (_, record)):
    output = ScoreWriter(f, TRIALS)
    futures=[pool.submit(score,base,*j) for j in jobs]
    for future in concurrent.futures.as_completed(futures):
        r=future.result(); output.write(r); f.flush()
        record(r)
        print(json.dumps({k:v for k,v in r.items() if k not in ['content','usage']},ensure_ascii=False),flush=True)
    t=AutoTokenizer.from_pretrained('/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B',local_files_only=True)
    synthetic={'source_uid':'synthetic_context_28k','meta':{},'raw_turns':[{'speaker':'患者','text':'头痛三天，没有发热。'},{'speaker':'医生','text':'请说明疼痛部位。'}]}
    # A deliberately repetitive, synthetic record, used only to test admission/memory.
    # This is never added to the clinical corpus or quality evaluation results.
    synthetic['raw_turns'].insert(1,{'speaker':'患者','text':t.decode(t.encode('我补充说明今天头痛，之前没有治疗。'*4000,add_special_tokens=False)[:27000])})
    r=score(base,synthetic,'off',True)
    output.write(r);f.flush()
    record(r)
    print(json.dumps(r,ensure_ascii=False),flush=True)
