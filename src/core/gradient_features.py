from __future__ import annotations
import math
from collections import defaultdict
import torch


def capture_parameters_cpu(model):
    return {name:param.detach().cpu().clone() for name,param in model.named_parameters() if param.requires_grad}


def gradient_features(model):
    sq_sum=0.0
    nonzero=0
    finite=True
    layers=defaultdict(float)
    param_count=0
    for name,param in model.named_parameters():
        if not param.requires_grad or param.grad is None: continue
        g=param.grad.detach().float()
        finite=finite and bool(torch.isfinite(g).all().item())
        norm_sq=float(torch.sum(g*g,dtype=torch.float64).item())
        sq_sum+=norm_sq
        nonzero+=int(torch.count_nonzero(g).item())
        param_count+=g.numel()
        layer=name.split('.',1)[0]
        layers[layer]+=norm_sq
    head=model.get_output_embeddings() if hasattr(model,'get_output_embeddings') else None
    head_norm=None
    tied=None
    if head is not None and head.weight.grad is not None:
        head_norm=float(head.weight.grad.detach().float().norm().item())
        emb=model.get_input_embeddings() if hasattr(model,'get_input_embeddings') else None
        tied=bool(emb is not None and emb.weight.data_ptr()==head.weight.data_ptr())
    return {
      'global_grad_norm':math.sqrt(sq_sum),'grad_nonzero_elements':nonzero,'grad_parameter_elements':param_count,
      'grad_nonzero_fraction':(nonzero/param_count if param_count else 0.0),'grad_finite':finite,
      'layer_grad_norms':{k:math.sqrt(v) for k,v in layers.items()},'lm_head_grad_norm':head_norm,'lm_head_tied_to_embeddings':tied,
    }


def parameter_update_features(before:dict,model):
    layer_sq=defaultdict(float); total_sq=0.0; total_before_sq=0.0; changed=0; total=0; max_abs=0.0
    with torch.no_grad():
        for name,param in model.named_parameters():
            if not param.requires_grad or name not in before: continue
            old=before[name].to(device=param.device,dtype=torch.float32)
            delta=param.detach().float()-old
            dsq=float(torch.sum(delta*delta,dtype=torch.float64).item())
            bsq=float(torch.sum(old*old,dtype=torch.float64).item())
            total_sq+=dsq; total_before_sq+=bsq
            layer_sq[name.split('.',1)[0]]+=dsq
            changed+=int(torch.count_nonzero(delta).item()); total+=delta.numel()
            if delta.numel(): max_abs=max(max_abs,float(delta.abs().max().item()))
    return {
      'update_l2_norm':math.sqrt(total_sq),'parameter_before_l2_norm':math.sqrt(total_before_sq),
      'relative_update_norm':math.sqrt(total_sq)/(math.sqrt(total_before_sq)+1e-30),
      'changed_parameter_elements':changed,'parameter_elements':total,
      'changed_parameter_fraction':changed/total if total else 0.0,'max_abs_update':max_abs,
      'layer_update_norms':{k:math.sqrt(v) for k,v in layer_sq.items()},
    }


def parameter_dot(grad_a:dict,grad_b:dict) -> float:
    total=0.0
    for name,a in grad_a.items():
        b=grad_b.get(name)
        if b is not None:
            total+=float(torch.sum(a.detach().double()*b.detach().double(),dtype=torch.float64).item())
    return total


def gradients_cpu(model):
    return {name:param.grad.detach().cpu().clone() for name,param in model.named_parameters() if param.requires_grad and param.grad is not None}
