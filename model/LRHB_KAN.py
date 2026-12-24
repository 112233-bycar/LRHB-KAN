"""Build the six locally routed mappings in the two-scale bridge."""
import math
import torch
from torch.nn import init
from . import backbone
from .basis_experts import make_spkal
from .adaptive_kan import DualBasisKAN
from .ablation_factory import install_variant

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
    elif classname.find('BatchNorm') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)

def build_model(device="cpu", seed=42):
    backbone.SPKAL = make_spkal("sine")
    net = backbone.Backbone(1, 1, mode="train", deepsuper=True).to(device)
    net.apply(weights_init_kaiming)
    install_variant(net, "B4", basis="bspline", grid=5)
    gen = torch.Generator().manual_seed(seed * 10000 + 2)
    branches = [m for m in net.modules() if isinstance(m, DualBasisKAN)]
    assert len(branches) == 6
    with torch.no_grad():
        for m in branches:
            scale = m.second.kernel.spline_scaler
            bound = 1 / math.sqrt(scale.shape[1])
            scale.copy_(torch.empty_like(scale, device="cpu").uniform_(-bound, bound, generator=gen))
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 14237766
    return net.to(device)
