"""Install B0-B5 inside existing PCM layers; encoder and decoder unchanged."""
from types import MethodType
import torch
from torch import nn
from .Sin_KAN import SPKAL
from .basis_experts import make_spkal
from .adaptive_kan import DualBasisKAN

def spatial_forward(self,x,H,W):
    B,N,_=x.shape
    for i in [1,2,3]:
        fc=getattr(self,f'fc{i}')
        if isinstance(fc,DualBasisKAN):x=fc(x,H,W)
        else:x=fc(x.reshape(B*N,x.shape[-1])).reshape(B,N,-1)
        x=getattr(self,f'dwconv_{i}')(x,H,W)
    return x

def install_variant(model,variant,basis='bspline',grid=5,wide_hidden=None):
    if variant not in [f'B{i}' for i in range(6)]:raise ValueError(variant)
    layers=[m for m in model.modules() if m.__class__.__name__=='KANLayer']
    if not layers:raise ValueError('No PCM KAN layers found')
    if variant=='B0':return model
    cpu_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    for layer in layers:
        C=layer.dim
        if variant=='B5':
            if wide_hidden is None:raise ValueError('Select width by actual parameter count first')
            dims=[(C,wide_hidden),(wide_hidden,wide_hidden),(wide_hidden,C)]
        else:dims=[(C,C)]*3
        for i,(inc,outc) in enumerate(dims,1):
            old=getattr(layer,f'fc{i}')
            if variant in ['B2','B3','B4']:
                fc=DualBasisKAN(inc,outc,grid_size=grid,routing={'B2':'fixed','B3':'global','B4':'local'}[variant],basis=basis)
            else:fc=make_spkal(basis if variant=='B1' else 'sine')(inc,outc,grid_size=grid)
            if variant in ['B2','B3','B4']:
                # Match B0/B1 backbone, ENM and coefficient initialization exactly.
                fc.base_weight.data.copy_(old.base_weight.data)
                nonlinear={k:v for k,v in old.state_dict().items() if k!='base_weight'}
                fc.sine.kernel.load_state_dict(nonlinear,strict=True)
                fc.second.kernel.load_state_dict(nonlinear,strict=True)
            elif variant=='B1':fc.load_state_dict(old.state_dict(),strict=True)
            setattr(layer,f'fc{i}',fc)
            if variant=='B5':
                cls=getattr(layer,f'dwconv_{i}').__class__
                setattr(layer,f'dwconv_{i}',cls(outc))
                dw=getattr(layer,f'dwconv_{i}')
                nn.init.kaiming_normal_(dw.dwconv.weight,a=0,mode='fan_in')
                nn.init.normal_(dw.bn.weight,1.,.02);nn.init.zeros_(dw.bn.bias)
        layer.forward=MethodType(spatial_forward,layer)
    # Installing extra branches must not change subsequent sampling/augmentation RNG.
    torch.set_rng_state(cpu_rng)
    if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
    return model

def parameter_count(model):return sum(p.numel() for p in model.parameters() if p.requires_grad)
