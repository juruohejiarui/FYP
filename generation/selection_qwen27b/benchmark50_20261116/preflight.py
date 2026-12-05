from pathlib import Path
import hashlib
import json
import struct
from transformers import AutoTokenizer
from evaluate_frozen import messages

p=Path(__file__).resolve().parent
models=Path('/home/hjr/Documents/Resources/Models/Chats')
template=(models/'Qwen3.8-27B/chat_template.jinja').read_text()
if not (p/'chat_template.jinja').exists():(p/'chat_template.jinja').write_text(template)
assert (p/'chat_template.jinja').read_text()==template
rows=[json.loads(x) for x in (p/'samples_50.jsonl').read_text().splitlines()]
summary={};reference=None
for precision,name in [('bf16','Qwen3.8-27B'),('fp8','Qwen3.8-27B-FP8'),('nvfp4','Qwen3.8-27B-NVFP4')]:
    model=models/name;c=json.loads((model/'config.json').read_text());q=c.get('quantization_config',{})
    idx=json.loads((model/'model.safetensors.index.json').read_text());shards=sorted(set(idx['weight_map'].values()));info=[]
    for name in shards:
        f=model/name
        with f.open('rb') as h:
            n=struct.unpack('<Q',h.read(8))[0];header=json.loads(h.read(n))
        end=max(v['data_offsets'][1] for k,v in header.items() if k!='__metadata__')
        assert 8+n+end==f.stat().st_size,name
        info.append({'name':name,'bytes':f.stat().st_size})
    t=AutoTokenizer.from_pretrained(model,local_files_only=True)
    encoded=[t.apply_chat_template(messages(r,True),chat_template=template,tokenize=True,return_dict=True,add_generation_prompt=True,enable_thinking=True,preserve_thinking=False,reasoning_effort='low')['input_ids'] for r in rows]
    if reference is None:reference=encoded
    assert encoded==reference,f'Tokenized inputs differ: {precision}'
    summary[precision]={'model_path':str(model),'architectures':c['architectures'],'quant_method':q.get('quant_method','bf16'),'quant_algo':q.get('quant_algo'),'producer':q.get('producer'),'weight_block_size':q.get('weight_block_size'),'shards':info,'total_weight_bytes':sum(x['bytes'] for x in info),'config_sha256':hashlib.sha256((model/'config.json').read_bytes()).hexdigest(),'tokenizer_sha256':hashlib.sha256((model/'tokenizer.json').read_bytes()).hexdigest(),'tokenized_inputs_equal':True,'input_tokens_min':min(map(len,encoded)),'input_tokens_max':max(map(len,encoded))}
manifest={'seed':20261116,'main_trials':450,'repeat_trials':15,'budgets':[256,512,1024],'effort':'low','repeat_sample_indices_zero_based':[0,10,20,30,40],'main_seed':42,'repeat_seed':43,'concurrency':8,'context':32768,'kv_cache_bytes':25769803776,'kv_dtype':'bf16 via model dtype bf16 and auto cache','model_order':['nvfp4','fp8','bf16'],'files_sha256':{name:hashlib.sha256((p/name).read_bytes()).hexdigest() for name in ['samples_50.jsonl','sample_manifest.json','prompt.txt','evaluate_frozen.py','run_trials.py','serve_precision.sh','chat_template.jinja']},'models':summary}
(p/'experiment_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps({k:{x:v for x,v in m.items() if x!='shards'} for k,m in summary.items()},ensure_ascii=False),flush=True)
