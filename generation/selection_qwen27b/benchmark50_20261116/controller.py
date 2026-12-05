"""Sequential model lifecycle; never loads two models at once."""
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import urllib.request

# Preserve direct script execution from the experiment directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from generation.score_csv import TRIALS, input_path, read_rows

p=Path(__file__).resolve().parent
os.chdir(p)
py='/home/hjr/miniconda3/envs/vllm/bin/python'
lock=p/'controller.lock'
fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
def state(**kw):
    kw['timestamp']=time.time();(p/'state.json').write_text(json.dumps(kw,ensure_ascii=False,indent=2));print(json.dumps(kw,ensure_ascii=False),flush=True)
def active(pid):
    f=Path(f'/proc/{pid}/stat')
    try:return f.read_text().split(') ',1)[1][0]!='Z'
    except FileNotFoundError:return False
def stop_screen(name,log):
    sockets=subprocess.run(['screen','-ls'],capture_output=True,text=True).stdout
    if name not in sockets:return
    ids=[]
    if log.exists():ids=[int(x) for x in re.findall(r'EngineCore pid=(\d+)',log.read_text(errors='replace'))]
    subprocess.run(['screen','-S',name,'-X','quit'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for i in range(90):
        if not any(active(pid) for pid in set(ids)):break
        time.sleep(2)
    assert not any(active(pid) for pid in set(ids)),f'Engine not released for {name}'
    for i in range(20):
        try:
            urllib.request.urlopen('http://127.0.0.1:19198/health',timeout=2)
        except Exception:break
        time.sleep(1)
    else:raise RuntimeError('Port still serving after stopping owned model')
def count_ok(precision):
    f=input_path(p/(precision+'_results.csv'))
    if not f.exists():return 0
    return len({(r['source_uid'],r['mode'],r['repeat']) for r in read_rows(f, TRIALS, follow=True) if 'scores' in r and 'error' not in r})
try:
    state(stage='preflight')
    subprocess.run([py,str(p/'preflight.py')],check=True)
    # Stop the FP8 service observed before this experiment. Keep the download screen alone.
    stop_screen('415073.qwen27b-fp8-score',p.parent/'fp8_comparison/vllm_fp8.log')
    for precision in ['nvfp4','fp8','bf16']:
        if count_ok(precision)==155:
            state(stage='skip_complete',precision=precision);continue
        logfile=p/(precision+'_vllm.log')
        # A controller resumed after interruption may still own a live benchmark server.
        stop_screen('qwen50-server',logfile)
        if logfile.exists():logfile.rename(p/(precision+f'_vllm_previous_{int(time.time())}.log'))
        state(stage='loading',precision=precision)
        cmd='exec bash '+shlex.quote(str(p/'serve_precision.sh'))+' '+precision+' > '+shlex.quote(str(logfile))+' 2>&1'
        subprocess.run(['screen','-dmS','qwen50-server','bash','-c',cmd],check=True)
        ready=False
        for i in range(240):
            try:
                with urllib.request.urlopen('http://127.0.0.1:19198/v1/models',timeout=3) as f:models=json.load(f)
                ready=True;break
            except Exception:pass
            sockets=subprocess.run(['screen','-ls'],capture_output=True,text=True).stdout
            if '.qwen50-server' not in sockets:raise RuntimeError(f'{precision} server exited; inspect {logfile}')
            time.sleep(5)
        assert ready,f'{precision} startup timeout'
        (p/(precision+'_models.json')).write_text(json.dumps(models,ensure_ascii=False,indent=2))
        state(stage='benchmark',precision=precision,valid_before=count_ok(precision),expected=155)
        with (p/(precision+'_trials.log')).open('a') as f:
            for attempt in range(2):
                r=subprocess.run([py,str(p/'run_trials.py'),precision,'--workers','8'],stdout=f)
                if r.returncode==0:break
            else:raise RuntimeError(f'{precision} incomplete after retry')
        state(stage='precision_complete',precision=precision,valid=count_ok(precision))
        # Leave the last model running for review; otherwise release it before the next.
        if precision!='bf16':stop_screen('qwen50-server',logfile)
    state(stage='complete',counts={k:count_ok(k) for k in ['bf16','fp8','nvfp4']})
except Exception as e:
    state(stage='error',error=str(e));raise
finally:
    lock.unlink(missing_ok=True)
