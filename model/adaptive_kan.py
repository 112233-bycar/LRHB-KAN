"""Shared-base dual KAN. No pretrained-network fusion or sparse routing."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .Sin_KAN import SPKAL
from .basis_experts import make_spkal

class LocalFeatureRouter(nn.Module):
    """Four channel-reduced3x3 statistics -> one gate per spatial position."""
    def __init__(self,hidden=16):
        super().__init__()
        self.w1=nn.Parameter(torch.empty(hidden,4));self.b1=nn.Parameter(torch.zeros(hidden))
        self.w2=nn.Parameter(torch.zeros(1,hidden));self.b2=nn.Parameter(torch.zeros(1))
        nn.init.kaiming_uniform_(self.w1,a=math.sqrt(5))
    def forward(self,x,H,W):
        B,N,C=x.shape
        if N!=H*W:raise ValueError('Token count must equal H*W')
        im=x.transpose(1,2).reshape(B,C,H,W)
        padded=F.pad(im,(1,1,1,1),mode='replicate')
        mean=F.avg_pool2d(padded,3,stride=1)
        # Signed channel means cancel after LayerNorm. Use local activation
        # magnitude mean so the descriptor retains signal instead of near-zero noise.
        magnitude_mean=F.avg_pool2d(F.pad(im.abs(),(1,1,1,1),mode='replicate'),3,stride=1)
        var=(F.avg_pool2d(padded.square(),3,stride=1)-mean.square()).clamp_min(0)
        dy=F.pad(im[:,:,1:]-im[:,:,:-1],(0,0,0,1))
        dx=F.pad(im[:,:,:,1:]-im[:,:,:,:-1],(0,1,0,0))
        gradient=torch.sqrt(dx.square()+dy.square()+1e-8)
        features=torch.stack([magnitude_mean.mean(1),var.mean(1),gradient.mean(1),(im-mean).abs().mean(1)],dim=-1).reshape(B,N,4)
        features=torch.sign(features)*torch.log1p(features.abs())
        return torch.sigmoid(F.linear(F.silu(F.linear(features,self.w1,self.b1)),self.w2,self.b2))

class NonlinearExpert(nn.Module):
    def __init__(self,layer):
        super().__init__();self.kernel=layer
        del self.kernel.base_weight
    def forward(self,x):
        k=self.kernel
        return F.linear(k.trig_basis(x).flatten(1),k.scaled_spline_weight.flatten(1))

class DualBasisKAN(nn.Module):
    def __init__(self,in_features,out_features,grid_size=5,routing='local',basis='bspline'):
        super().__init__()
        if routing not in ['fixed','global','local']:raise ValueError(routing)
        s=SPKAL(in_features,out_features,grid_size=grid_size)
        self.base_weight=nn.Parameter(s.base_weight.detach().clone());self.base_activation=s.base_activation
        self.sine=NonlinearExpert(s)
        self.second=NonlinearExpert(make_spkal(basis)(in_features,out_features,grid_size=grid_size))
        self.routing=routing;self.in_features=in_features;self.out_features=out_features
        if routing=='local':self.router=LocalFeatureRouter()
        if routing=='global':self.gate_logit=nn.Parameter(torch.zeros(()))
        self.last_gate=None
    def forward(self,x,H,W):
        if x.ndim!=3 or x.shape[1]!=H*W or x.shape[2]!=self.in_features:raise ValueError('Expected[B,H*W,Cin]')
        B,N,C=x.shape;flat=x.reshape(B*N,C)
        if self.routing=='local':g=.05+.90*self.router(x,H,W)
        elif self.routing=='global':g=(.05+.90*self.gate_logit.sigmoid()).expand(B,N,1)
        else:g=x.new_full((B,N,1),.5)
        self.last_gate=g.detach()
        expanded=g.expand(B,N,self.out_features)
        base=F.linear(self.base_activation(flat),self.base_weight).reshape(B,N,self.out_features)
        a=self.sine(flat).reshape_as(base);b=self.second(flat).reshape_as(base)
        return base+expanded*a+(1-expanded)*b
