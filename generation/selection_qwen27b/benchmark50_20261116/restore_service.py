"""Restore the FP8 service that was active before the comparison."""
from pathlib import Path
import json
import re
import shlex
import subprocess
import time
import urllib.request

p=Path(__file__).resolve().parent
while True:
    try:state=json.loads((p/'state.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
    if state.get('stage')=='error':raise SystemExit('Benchmark error: leave service available for diagnosis')
    if state.get('stage')=='complete':break
    time.sleep(5)
ids=set(map(int,re.findall(r'EngineCore pid=(\d+)',(p/'bf16_vllm.log').read_text(errors='replace'))))
subprocess.run(['screen','-S','qwen50-server','-X','quit'],check=True)
def active(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1][0]!='Z'
    except FileNotFoundError:return False
for i in range(90):
    if not any(active(pid) for pid in ids):break
    time.sleep(2)
assert not any(active(pid) for pid in ids),'BF16 engine has not released memory'
cmd='exec bash '+shlex.quote(str(p.parent/'serve_fp8.sh'))+' > '+shlex.quote(str(p/'restored_fp8_vllm.log'))+' 2>&1'
subprocess.run(['screen','-dmS','qwen27b-fp8-score','bash','-c',cmd],check=True)
for i in range(240):
    try:
        with urllib.request.urlopen('http://127.0.0.1:19198/v1/models',timeout=3) as f:models=json.load(f)
        assert Path(models['data'][0]['root']).name=='Qwen3.8-27B-FP8'
        break
    except Exception:time.sleep(5)
else:raise SystemExit('Restored FP8 startup timeout')
body={'model':'qwen3.8-27b','messages':[{'role':'user','content':'只回答OK'}],'max_tokens':16,'temperature':0,'chat_template_kwargs':{'enable_thinking':False}}
req=urllib.request.Request('http://127.0.0.1:19198/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
with urllib.request.urlopen(req,timeout=120) as f:smoke=json.load(f)
assert smoke['choices'][0]['finish_reason']=='stop'
result={'restored':True,'timestamp':time.time(),'screen':'qwen27b-fp8-score','model_path':models['data'][0]['root'],'max_model_len':models['data'][0]['max_model_len'],'max_num_seqs':4,'smoke_response':smoke['choices'][0]['message'].get('content')}
(p/'service_restoration.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(json.dumps(result,ensure_ascii=False),flush=True)
