from __future__ import annotations
from typing import Any
import torch
from .rollout import render_prompt
from .math_verifier import verify_completion


def greedy_generate(model,tokenizer,row:dict[str,Any],system_prompt:str,max_new_tokens:int):
    rendered,ids=render_prompt(tokenizer,system_prompt,row['problem'])
    device=next(model.parameters()).device
    ids=ids.to(device)
    model.eval()
    with torch.inference_mode():
        out=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,use_cache=True,max_new_tokens=max_new_tokens,
          num_beams=1,num_return_sequences=1,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,
          repetition_penalty=1.0,no_repeat_ngram_size=0,renormalize_logits=False)
    response_ids=out[0,ids.shape[1]:]
    values=response_ids.detach().cpu().tolist()
    eos=bool(values and tokenizer.eos_token_id is not None and values[-1]==tokenizer.eos_token_id)
    truncated=bool(len(values)>=max_new_tokens and not eos)
    response=tokenizer.decode(response_ids,skip_special_tokens=True)
    reward,status,pred=verify_completion(response,row['answer'],truncated=truncated)
    return {'prompt_id':row['prompt_id'],'problem_hash':row['problem_hash'],'split':row['split'],'prompt':rendered,
      'response':response,'prompt_token_ids':ids[0].detach().cpu().tolist(),'response_token_ids':values,
      'reward':reward,'reward_status':status,'prediction':pred,'response_length':len(values),
      'finish_reason':'eos' if eos else ('max_new_tokens' if truncated else 'stopped_without_eos'),
      'eos_terminated':eos,'truncated_at_cap':truncated}
