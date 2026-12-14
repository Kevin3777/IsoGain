from __future__ import annotations
import time
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_policy(model_path: str, device: str='cuda:0'):
    tokenizer=AutoTokenizer.from_pretrained(model_path,local_files_only=True,trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token
    model=AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.config.use_cache=False
    model.eval()
    return model,tokenizer


def render_prompt(tokenizer,system_prompt: str,problem: str) -> tuple[str,torch.Tensor]:
    messages=[{'role':'system','content':system_prompt},{'role':'user','content':problem}]
    ids=tokenizer.apply_chat_template(messages,add_generation_prompt=True,return_tensors='pt')
    if not torch.is_tensor(ids):
        ids=torch.tensor(ids,dtype=torch.long)
    if ids.ndim==1:
        ids=ids.unsqueeze(0)
    rendered=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    return rendered,ids


def compute_response_logprobs(model,full_ids: torch.Tensor,prompt_len: int,response_len: int,autocast: bool=True) -> torch.Tensor:
    if response_len<=0:
        return torch.empty((0,),dtype=torch.float32,device=full_ids.device)
    device_type=full_ids.device.type
    ctx=torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(autocast and device_type=='cuda'))
    with ctx:
        out=model(input_ids=full_ids,attention_mask=torch.ones_like(full_ids),use_cache=False)
        logits=out.logits[:,prompt_len-1:prompt_len+response_len-1,:].float()
    labels=full_ids[:,prompt_len:prompt_len+response_len]
    lp=torch.log_softmax(logits,dim=-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)
    return lp.squeeze(0)


def trim_generated_tokens(raw_tokens, eos_token_id, max_new_tokens):
    """Remove batch padding after the first generated EOS and classify the true finish."""
    tokens=[int(x) for x in raw_tokens]
    if eos_token_id is not None:
        try:
            end=tokens.index(int(eos_token_id))
            return tokens[:end+1], True, False, len(tokens)-end-1
        except ValueError:
            pass
    truncated=len(tokens)>=int(max_new_tokens)
    return tokens, False, truncated, 0


def generate_group(model,tokenizer,row:dict[str,Any],system_prompt:str,group_size:int,seed:int,max_new_tokens:int,temperature:float=1.0,top_p:float=1.0,top_k:int=0,autocast:bool=True):
    rendered,prompt_ids=render_prompt(tokenizer,system_prompt,row['problem'])
    device=next(model.parameters()).device
    prompt_ids=prompt_ids.to(device)
    batched=prompt_ids.expand(group_size,-1).contiguous()
    model.eval()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    started=time.perf_counter()
    with torch.inference_mode():
        ctx=torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=(autocast and device.type=='cuda'))
        with ctx:
            generated=model.generate(
                input_ids=batched,
                attention_mask=torch.ones_like(batched),
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                max_new_tokens=int(max_new_tokens),
                repetition_penalty=1.0,
                no_repeat_ngram_size=0,
                num_beams=1,
                num_return_sequences=1,
                renormalize_logits=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True,
                return_dict_in_generate=False,
            )
    elapsed=time.perf_counter()-started
    prompt_len=batched.shape[1]
    eos_id=tokenizer.eos_token_id
    records=[]
    for i in range(group_size):
        full=generated[i:i+1]
        response_ids=full[0,prompt_len:]
        raw_ids=response_ids.detach().cpu().tolist()
        ids_list,eos,truncated,padded_after_eos=trim_generated_tokens(raw_ids,eos_id,max_new_tokens)
        finish='eos' if eos else ('max_new_tokens' if truncated else 'stopped_without_eos')
        true_response_ids=torch.tensor(ids_list,dtype=torch.long,device=device).unsqueeze(0)
        true_full=torch.cat([prompt_ids,true_response_ids],dim=1)
        text=tokenizer.decode(true_response_ids[0],skip_special_tokens=True)
        with torch.no_grad():
            old_lp=compute_response_logprobs(model,true_full,prompt_len,len(ids_list),autocast=autocast)
        old_list=old_lp.detach().cpu().tolist()
        records.append({
            'prompt_id':row['prompt_id'],'problem_hash':row['problem_hash'],'split':row['split'],
            'rollout_id':i,'prompt':rendered,'response':text,
            'prompt_token_ids':prompt_ids[0].detach().cpu().tolist(),'response_token_ids':ids_list,
            'reward':None,'reward_status':None,'response_length':len(ids_list),'finish_reason':finish,
            'seed':int(seed),'seed_scheme':'per_prompt_batch_seed_shared_rng_order','old_token_logprobs':old_list,
            'sequence_logprob':float(sum(old_list)),'generation_seconds_group':elapsed,
            'truncated_at_cap':truncated,'eos_terminated':eos,'generated_padding_tokens_after_eos':padded_after_eos,
        })
    return records
