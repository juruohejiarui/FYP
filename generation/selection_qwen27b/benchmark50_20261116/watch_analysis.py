"""Keep partial tables current; render final figures only when all trials finish."""
from pathlib import Path
import json
import subprocess
import time

p=Path(__file__).resolve().parent
while True:
    try:state=json.loads((p/'state.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
    subprocess.run(['/home/hjr/miniconda3/envs/vllm/bin/python',str(p/'analyze.py')],check=True)
    if state.get('stage')=='error':
        print('Controller stopped with error; partial analysis preserved',flush=True);break
    if state.get('stage')=='complete':
        s=json.loads((p/'summary.json').read_text());assert s['complete']
        subprocess.run(['/home/hjr/miniconda3/envs/aiaa3201/bin/python',str(p/'plot_results.py')],check=True)
        (p/'artifacts_ready.json').write_text(json.dumps({'ready':True,'timestamp':time.time(),'main':450,'repeats':15},indent=2))
        print('All 465 trials and figures ready',flush=True);break
    time.sleep(30)
