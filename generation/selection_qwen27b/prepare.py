"""Build a fresh pooled corpus, deduplicate, and measure actual chat-template tokens."""
import hashlib
import json
from pathlib import Path
import re
import sys
from transformers import AutoTokenizer
from evaluate import messages

root = Path(__file__).resolve().parent
data = Path(sys.argv[1]) if len(sys.argv) > 1 else root
tokenizer = AutoTokenizer.from_pretrained('/home/hjr/Documents/Resources/Models/Chats/Qwen3.8-27B', local_files_only=True)
seen = set(); ids = set(); lengths = []; duplicate = []; manifest = []
with (root/'pool_unique.jsonl').open('w') as out:
    for name in ['A_initial_best', 'B_initial_convertible', 'C_followup_convertible']:
        for line in (data/(name+'.jsonl')).read_text().splitlines():
            r = json.loads(line)
            text = json.dumps([(t['speaker'], re.sub(r'\s+', '', t['text'])) for t in r['raw_turns']], ensure_ascii=False)
            digest = hashlib.sha256(text.encode()).hexdigest()
            if digest in seen:
                duplicate.append({'source_uid':r['source_uid'], 'hash':digest}); continue
            if r['source_uid'] in ids:
                raise ValueError('Conflicting source UID '+r['source_uid'])
            seen.add(digest); ids.add(r['source_uid'])
            encoded = tokenizer.apply_chat_template(messages(r), tokenize=True, add_generation_prompt=True, reasoning_effort='low', return_dict=True)
            n = len(encoded['input_ids'])
            lengths.append(n)
            manifest.append({'source_uid':r['source_uid'], 'sha256':digest, 'input_tokens':n, 'source_pool':name})
            out.write(json.dumps(r,ensure_ascii=False)+'\n')
lengths.sort()
stats={'unique_count':len(lengths),'normalized_duplicates':len(duplicate),'prompt_and_dialogue_tokens':{str(q):lengths[int(q*(len(lengths)-1))] for q in [0,.5,.9,.95,.99,1]},'over_28672':sum(n>28672 for n in lengths)}
(root/'token_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
(root/'pool_manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest))
(root/'duplicate_manifest.json').write_text(json.dumps(duplicate,ensure_ascii=False,indent=2))
print(json.dumps(stats,ensure_ascii=False),flush=True)
