from __future__ import annotations
from typing import Sequence
import torch


def group_advantages(rewards:Sequence[float],group_size:int,epsilon:float=1e-8):
    if len(rewards)%group_size:
        raise ValueError('rollouts must be divisible into complete prompt groups')
    result=[]; diagnostics=[]
    for start in range(0,len(rewards),group_size):
        group=torch.tensor(rewards[start:start+group_size],dtype=torch.float32)
        mean=group.mean()
        std=group.std(unbiased=False)
        zero=bool(std.item()<=epsilon)
        adv=torch.zeros_like(group) if zero else (group-mean)/(std+epsilon)
        result.extend(adv.tolist())
        diagnostics.append({'reward_mean':float(mean),'reward_std_population':float(std),'zero_variance':zero,'group_rewards':group.tolist(),'advantages':adv.tolist()})
    return result,diagnostics


def apply_pair_swap(advantages,rewards,prompt_ids,pair_indices,delta=None):
    """Only swap signed mass within a same-prompt, same-reward pair; no renormalization."""
    out=torch.as_tensor(advantages,dtype=torch.float32).clone()
    reward=torch.as_tensor(rewards,dtype=torch.float32)
    for i,j in pair_indices:
        if prompt_ids[i]!=prompt_ids[j]:
            raise ValueError(f'pair crosses prompts: {i},{j}')
        if float(reward[i])!=float(reward[j]):
            raise ValueError(f'pair crosses reward labels: {i},{j}')
        signed_delta=0.2*abs(float(out[i])) if delta is None else float(delta)
        out[i]+=signed_delta
        out[j]-=signed_delta
    return out


def count_clip_fraction(ratios:torch.Tensor,advantages:torch.Tensor,epsilon:float):
    mask=(ratios<1.0-epsilon)|(ratios>1.0+epsilon)
    return float(mask.float().mean().item()) if ratios.numel() else 0.0


def grpo_surrogate_loss(current_logprobs:torch.Tensor,old_logprobs:torch.Tensor,advantage:float,epsilon:float,mask:torch.Tensor):
    ratio=torch.exp(current_logprobs-old_logprobs)
    a=torch.full_like(ratio,float(advantage))
    clipped=torch.clamp(ratio,1.0-epsilon,1.0+epsilon)
    surrogate=torch.minimum(ratio*a,clipped*a)
    denom=mask.sum().clamp_min(1.0)
    loss=-(surrogate*mask).sum()/denom
    return loss,ratio
