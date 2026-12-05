"""Two head-only preference experts with exact delta-weight interpolation."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self,base,rank):
        super().__init__();self.base=copy.deepcopy(base)
        for p in self.base.parameters():p.requires_grad_(False)
        self.A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.A,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.A),self.B)


def set_module(root,name,module):
    parent,_,child=name.rpartition('.')
    setattr(root.get_submodule(parent) if parent else root,child,module)


def adapted_head(reference,rank=8,seed=1801):
    head=copy.deepcopy(reference).eval()
    for p in head.parameters():p.requires_grad_(False)
    # fork_rng restores global RNG so expert construction cannot change rollout draws.
    devices=[next(head.parameters()).device.index] if next(head.parameters()).is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for name,module in list(head.named_modules()):
            if isinstance(module,nn.Linear):set_module(head,name,LoRALinear(module,rank))
    return head


def adapter_state(head):
    return {name:p.detach().cpu().clone() for name,p in head.named_parameters() if name.endswith('.A') or name.endswith('.B')}


def merged_head(reference,real,adversarial,intensity):
    if not 0<=intensity<=1:raise ValueError('Preference intensity outside [0,1]')
    head=copy.deepcopy(reference).eval()
    with torch.no_grad():
        for name,module in head.named_modules():
            if isinstance(module,nn.Linear):
                # Interpolate effective delta matrices B@A; interpolating A/B
                # independently creates cross terms and is NOT weight mixing.
                dr=real[name+'.B'].to(module.weight)@real[name+'.A'].to(module.weight)
                da=adversarial[name+'.B'].to(module.weight)@adversarial[name+'.A'].to(module.weight)
                module.weight.add_((1-intensity)*dr+intensity*da)
    for p in head.parameters():p.requires_grad_(False)
    return head
