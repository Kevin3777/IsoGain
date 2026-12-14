"""CPU-only algebra tests, not vLLM integration tests."""
import json, math, tempfile
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
import train_task30_a_r3 as r

torch.manual_seed(42)
class Body(nn.Module):
    def __init__(self):
        super().__init__();self.embed_tokens=nn.Embedding(17,8);self.linear=nn.Linear(8,8)
    def forward(self,input_ids,attention_mask,use_cache=False):
        return SimpleNamespace(last_hidden_state=self.linear(self.embed_tokens(input_ids)).tanh())
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.model=Body();self.head=nn.Linear(8,17,bias=False);self.head.weight=self.model.embed_tokens.weight
    @property
    def device(self): return self.head.weight.device
    def get_output_embeddings(self): return self.head
m=Model()
items=[{'ids':[1,2,3,4,5],'prompt_len':2,'adv':0.7,'sampled_lp':[0.]*3}, {'ids':[8,2,1,6],'prompt_len':3,'adv':-1.2,'sampled_lp':[0.]}, {'ids':[1,3,2,4,5,6],'prompt_len':1,'adv':0.1,'sampled_lp':[0.]*5}]
ids,mask,pos,target,adv,_=r.prepare_batch(items,0,m.device)
assert len(target)==9 and target.tolist()==[3,4,5,6,3,2,4,5,6]
assert pos.tolist()==[1,2,3,8,12,13,14,15,16]
print('PASS token alignment and padding')
# Reference full logits vs chunked objective and gradients, tied output head.
full=m.head(m.model(ids,mask).last_hidden_state).reshape(-1,17).index_select(0,pos)
lp=F.log_softmax(full,dim=-1).gather(1,target[:,None]).squeeze(1)
loss=-(torch.exp(lp-lp.detach())*adv).sum()/len(target);loss.backward()
ref={n:p.grad.clone() for n,p in m.named_parameters()}
m.zero_grad(set_to_none=True)
chunk=r.selected_logprobs(m,ids,mask,pos,target)
assert torch.allclose(chunk,lp,atol=1e-6)
(-(torch.exp(chunk-chunk.detach())*adv).sum()/len(target)).backward()
for n,p in m.named_parameters(): assert torch.allclose(p.grad,ref[n],atol=1e-6,rtol=1e-5),n
print('PASS selected logprobs and tied-head gradients')
# Force >64 selected tokens, testing actual chunk boundaries.
long=[{'ids':[i%17 for i in range(141)],'prompt_len':3,'adv':0.4,'sampled_lp':[0.]*138}]
x,mask2,pos2,tgt2,adv2,_=r.prepare_batch(long,0,m.device)
m.zero_grad(set_to_none=True)
dense=F.log_softmax(m.head(m.model(x,mask2).last_hidden_state).reshape(-1,17).index_select(0,pos2),dim=-1).gather(1,tgt2[:,None]).squeeze(1)
(-dense.mean()).backward(); long_ref={n:p.grad.clone() for n,p in m.named_parameters()}
m.zero_grad(set_to_none=True)
chunk2=r.selected_logprobs(m,x,mask2,pos2,tgt2)
assert torch.allclose(dense,chunk2,atol=1e-6)
(-chunk2.mean()).backward()
for n,p in m.named_parameters(): assert torch.allclose(p.grad,long_ref[n],atol=1e-6,rtol=1e-5),n
print('PASS multiple vocabulary-head chunks')
r.backward_batch(m,items,0,1,len(target))
for n,p in m.named_parameters(): assert torch.allclose(p.grad,ref[n],atol=1e-6,rtol=1e-5),n
print('PASS microbatch global normalization')
a=r.advantage_values([1,0,1,0]);assert abs(sum(a))<1e-12 and abs(a[0]-0.5/(math.sqrt(1/3)+1e-4))<1e-12
assert r.advantage_values([1]*8)==[0]*8
print('PASS TRL-style sample standard deviation, zero signal')
with tempfile.TemporaryDirectory() as td:
    p=Path(td)/'q.json';p.write_text(json.dumps({'questions':[{'question_id':'1','prompt':'x','answer':'0'}]}))
    assert r.load_questions(p)[0]['gold']=='0'
    p.write_text(json.dumps({'questions':[{'question_id':'1','prompt':'x','answer':'0','role':'test'}]}))
    try:r.load_questions(p);raise AssertionError('role check failed')
    except ValueError:pass
print('PASS input schema and explicit role rejection')
print('ALL_CPU_TESTS_PASSED')
