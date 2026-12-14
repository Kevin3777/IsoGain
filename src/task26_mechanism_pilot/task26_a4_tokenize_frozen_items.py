#!/usr/bin/env python3
"""CPU-only tokenizer/prompt freeze for Task26 A4 role-frozen items."""
from __future__ import annotations
import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT=Path('/data/user/ywang404/AAA_Workshop/Iso-Gain-RLVR')
ART=ROOT/'artifacts/p1b1_v2'
SET=ART/'task26_pilot2a_v3/a4/v2_step17_exposed_math'
TOK=ROOT/'models/Qwen3-4B-Base'
T18=ART/'task18/nonmath_probe'

def read_jsonl(p):
    with p.open(encoding='utf-8',newline='') as f:
        return [json.loads(line) for line in f if line.strip()]

def main():
    inp=SET/'TASK26_A4_FROZEN_ITEMS.jsonl'
    out=SET/'TASK26_A4_PROMPT_TOKENIZATION.jsonl'
    summary_path=SET/'TASK26_A4_TOKENIZATION_SUMMARY.json'
    if out.exists() or summary_path.exists():
        raise FileExistsError('tokenization output exists; refusing to overwrite')
    items=read_jsonl(inp)
    tokenizer=AutoTokenizer.from_pretrained(str(TOK),local_files_only=True,use_fast=True)
    old=json.loads((T18/'TASK18_NONMATH_TOKENIZATION.json').read_text(encoding='utf-8'))
    expected={k:[int(vv) for vv in v[0]] for k,v in old['label_suffix_tokenizations'].items()}
    result=[]; roles={}; task_counts={}; max_prompt={}
    for item in items:
        roles[item['task']+':'+item['role']]=roles.get(item['task']+':'+item['role'],0)+1
        task_counts[item['task']]=task_counts.get(item['task'],0)+1
        if item['task']=='math':
            msgs=[{'role':'system','content':item['system_prompt']},{'role':'user','content':item['user_prompt']}]
            prompt=tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
            ids=list(map(int,tokenizer.apply_chat_template(msgs,tokenize=True,add_generation_prompt=True)))
            if tokenizer.encode(prompt,add_special_tokens=False)!=ids:
                raise RuntimeError(f'math prompt tokenizer round trip failed: {item["question_id"]}')
            result.append({'question_id':item['question_id'],'task':'math','role':item['role'],'prompt':prompt,'prompt_token_ids':ids,'prompt_token_count':len(ids),'tokenizer_path':str(TOK),'tokenizer_class':tokenizer.__class__.__name__,'chat_template_applied_once':True,'gold_in_prompt':False})
        else:
            prompt=item['prompt']
            pids=list(map(int,tokenizer(prompt,add_special_tokens=True)['input_ids']))
            suffixes={}; full_ids={}
            for lab in ['A','B','C','D']:
                full=list(map(int,tokenizer(prompt+lab+'\n',add_special_tokens=True)['input_ids']))
                if full[:len(pids)]!=pids:
                    raise RuntimeError(f'MMLU prefix boundary changed for {item["question_id"]}/{lab}')
                suffix=full[len(pids):]
                if suffix!=expected[lab]:
                    raise RuntimeError(f'Task18 suffix tokenization mismatch {item["question_id"]}/{lab}: {suffix} != {expected[lab]}')
                suffixes[lab]=suffix; full_ids[lab]=full
            result.append({'question_id':item['question_id'],'task':'nonmath','role':item['role'],'prompt':prompt,'prompt_token_ids':pids,'prompt_token_count':len(pids),'option_suffix_token_ids':suffixes,'option_full_token_ids':full_ids,'option_suffix_token_counts':{k:len(v) for k,v in suffixes.items()},'tokenizer_path':str(TOK),'tokenizer_class':tokenizer.__class__.__name__,'prompt_template':'Task18 verified actual-newline Question/choices/Answer protocol','gold_in_prompt':False})
        max_prompt[item['task']]=max(max_prompt.get(item['task'],0),len(result[-1]['prompt_token_ids']))
    with out.open('w',encoding='utf-8',newline='\n') as f:
        for row in result: f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    summary={'status':'TOKENIZED_AND_PROMPT_FROZEN','items':len(result),'counts_by_task':task_counts,'counts_by_task_role':roles,'max_prompt_tokens':max_prompt,'mmlu_suffix_tokenization_matches_task18':True,'mmlu_suffix_ids':expected,'tokenizer_path':str(TOK),'tokenizer_local_files_only':True,'no_model_weights_loaded':True,'no_gold_inserted_into_prompts':True}
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
