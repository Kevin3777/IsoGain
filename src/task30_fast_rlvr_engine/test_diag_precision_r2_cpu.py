"""Small CPU integration test with actual R3 interfaces, no production weights/data."""
import math
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
import diag_grad_precision_r2 as d
r3=d.r3
torch.set_num_threads(1); torch.manual_seed(8)
d.check_api()
class Body(nn.Module):
    def __init__(self):
        super().__init__(); self.embed_tokens=nn.Embedding(23,8); self.qkv=nn.Linear(8,24); self.out=nn.Linear(8,8)
    def forward(self,input_ids,attention_mask,use_cache=False):
        h=self.embed_tokens(input_ids); q,k,v=self.qkv(h).chunk(3,-1)
        L=h.shape[1]; mask=torch.ones(L,L,dtype=torch.bool,device=h.device).tril()[None,None] & attention_mask[:,None,None,:].bool()
        a=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask)[:,0]
        return SimpleNamespace(last_hidden_state=(h+self.out(a)).tanh())
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.model=Body(); self.head=nn.Linear(8,23,bias=False); self.head.weight=self.model.embed_tokens.weight
    @property
    def device(self):return self.head.weight.device
    def get_output_embeddings(self):return self.head

def group(qid,rewards):
    return [{'question_id':qid,'ids':[1,2]+[3+(j+i)%20 for j in range(3+i%4)],'prompt_len':2,
             'sampled_lp':[-3.]*(3+i%4),'reward':float(r),'adv':a} for i,(r,a) in enumerate(zip(rewards,r3.advantage_values(rewards)))]
items=group('a',[1,0,1,0,0,1,0,0])+group('b',[0]*8)+group('c',[1,0,0,0,0,0,0,0])
assert d.validate_items(items,8)['mixed_groups']==2
assert len(d.select_groups(items,8,2))==16
assert [x['question_id'] for x in d.select_groups(items,8,2)[::8]]==['a','c']
try:
    bad=[dict(x) for x in items];bad[0]['adv']=0.;d.validate_items(bad,8);raise AssertionError('bad adv accepted')
except ValueError:pass
print('PASS R3 interfaces, complete mixed/zero groups, validation and selection')
model=Model();initial={n:p.detach().clone() for n,p in model.named_parameters()};total=sum(len(x['ids'])-x['prompt_len'] for x in items)
a=d.grad_pass(model,items,0,1);b=d.grad_pass(model,items,0,16);c=d.grad_pass(model,items,0,16,True,True)
for x in (b,c):
    cmp=d.compare_passes(a,x);assert cmp['relative_l2']<2e-6,cmp;assert cmp['logprob_max']<2e-6,cmp
r3.backward_batch(model,items,0,16,total)
prod={n:p.grad.detach().clone() for n,p in model.named_parameters() if p.grad is not None}
assert d.compare_dicts(b[0],prod)['relative_l2']==0.
for n,p in model.named_parameters():assert torch.equal(p,initial[n])
print('PASS identical objective vs actual R3; MB1/MB16, padding, accumulation, no parameter change')
u1,_=d.adamw_delta(initial,a[0],1e-4,'cpu');u2,_=d.adamw_delta(initial,b[0],1e-4,'cpu')
print('Toy MB1 vs MB16 actual AdamW:', d.compare_dicts(u1,u2))
u1_repeat,_=d.adamw_delta(initial,a[0],1e-4,'cpu')
assert all(torch.equal(u1[n],u1_repeat[n]) for n in u1)
# Independent analytic first-step check, including clipping and epsilon.
g={'x':torch.tensor([3.,4.])}; w={'x':torch.tensor([0.125,-0.25])}
u,_=d.adamw_delta(w,g,1e-3,'cpu'); clipped=g['x']/(5.+1e-6)
expected=(w['x']-1e-3*clipped/(clipped.abs()+1e-8))-w['x']
assert torch.allclose(u['x'],expected,atol=1e-8,rtol=1e-5)
for n,p in model.named_parameters():assert torch.equal(p,initial[n])
print('PASS fresh-state real AdamW updates, original model unchanged')
try:d.compare_dicts({'x':torch.zeros(2)},{'x':torch.zeros(2)});raise AssertionError('zero accepted')
except RuntimeError:pass
# Exercise actual R3 rollout adapter with a deterministic fake engine/scorer.
# This is an interface fixture only, not GPU or reward validation.
import sys, types
v=types.ModuleType('vllm');v.SamplingParams=lambda **kw:SimpleNamespace(**kw)
old=sys.modules.get('vllm');sys.modules['vllm']=v
class Tokenizer:
    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        assert messages[0]['role']=='system' and add_generation_prompt
        return 'rendered:'+messages[1]['content']
    def encode(self,text,add_special_tokens=False):
        assert not add_special_tokens and text.startswith('rendered:');return [1,2]
class Engine:
    def generate(self,prompts,params,use_tqdm=False):
        assert all(p['prompt_token_ids']==[1,2] for p in prompts)
        assert params[0].n==8 and params[0].temperature==1. and params[0].top_p==1.
        return [SimpleNamespace(prompt_token_ids=p['prompt_token_ids'],outputs=[SimpleNamespace(text=str(i),token_ids=[3,4],logprobs=[{3:SimpleNamespace(logprob=-2.)},{4:SimpleNamespace(logprob=-3.)}],finish_reason='stop') for i in range(8)]) for p in prompts]
class Scorer:
    def score(self,protocol,text,gold):
        assert protocol=='C2' and gold=='1';r=int(text=='1');return True,bool(r),r,None
try:
    qs=[{'id':'q1','prompt':'test','rendered':False,'gold':'1'},{'id':'q2','prompt':'test2','rendered':False,'gold':'1'}]
    fixture,groups=r3.collect_rollouts(Engine(),Tokenizer(),qs,SimpleNamespace(group_size=8,max_tokens=16,max_model_len=64,seed=42),Scorer(),0)
    assert groups==[1.,1.] and d.validate_items(fixture,8)['valid_tokens']==32
finally:
    if old is None: del sys.modules['vllm']
    else:sys.modules['vllm']=old
print('PASS actual R3 rendering, token-ID rollout adapter, scorer contract (mock engine)')
print('ALL_DIAG_CPU_TESTS_PASSED')
