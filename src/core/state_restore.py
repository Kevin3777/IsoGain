from __future__ import annotations
import copy
import random
from pathlib import Path
from typing import Any
import numpy as np
import torch


def _cpu_copy(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_copy(v) for k,v in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def capture_state(model, optimizer=None) -> dict[str, Any]:
    return {
        'model': {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        'optimizer': _cpu_copy(optimizer.state_dict()) if optimizer is not None else None,
        'python_rng': random.getstate(),
        'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state().clone(),
        'cuda_rng': [x.cpu().clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
    }


def restore_state(state: dict[str, Any], model, optimizer=None) -> None:
    model.load_state_dict(state['model'], strict=True)
    if optimizer is not None and state.get('optimizer') is not None:
        # Optimizer implementations may mutate CPU scalar tensors (notably
        # AdamW's ``step``) after loading. Never let a branch update alias the
        # immutable snapshot payload.
        optimizer.load_state_dict(_cpu_copy(state['optimizer']))
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state.get('cuda_rng') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda_rng'])


def save_checkpoint(path: str | Path, model, optimizer, step: int, metadata: dict[str,Any] | None=None) -> None:
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=capture_state(model,optimizer)
    payload['step']=int(step)
    payload['metadata']=metadata or {}
    torch.save(payload,path)


def load_checkpoint(path: str | Path, model, optimizer=None, map_location='cpu') -> dict[str,Any]:
    payload=torch.load(Path(path),map_location=map_location,weights_only=False)
    restore_state(payload,model,optimizer)
    return payload
