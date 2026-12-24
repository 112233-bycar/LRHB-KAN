"""Single-basis screening layers. Sine remains the untouched SPKAL implementation."""
import math
import torch
from .Sin_KAN import SPKAL


class BasisSPKAL(SPKAL):
    """Same ENM, coefficients and scaler; replace only the nonlinear basis.

    All variants initialize through the original sine routine, preserving parameter
    shapes and RNG consumption. Grid5 produces11 coefficients (official padding).
    Input/output follow official flattened tokens: [tokens,in] -> [tokens,out].
    """
    def __init__(self, *args, basis='rbf', **kwargs):
        if basis not in ('rbf','morlet','bspline'):
            raise ValueError(basis)
        self._screen_basis=None
        super().__init__(*args, **kwargs)
        self._screen_basis=basis

    def trig_basis(self,x):
        if self._screen_basis is None:
            return super().trig_basis(x)
        if x.ndim!=2 or x.shape[1]!=self.in_features:
            raise ValueError('Expected flattened [tokens,in_features]')
        h=self.grid[:,1:2]-self.grid[:,:1]
        centers=(self.grid[:,:-1]+self.grid[:,1:])/2
        z=(x.unsqueeze(-1)-centers.unsqueeze(0))/h.unsqueeze(0)
        if self._screen_basis=='rbf':
            return torch.exp(-.5*z.square())
        if self._screen_basis=='morlet':
            # Real, zero-mean corrected Morlet; fixed frequency5, width one cell.
            return (torch.cos(5*z)-math.exp(-12.5))*torch.exp(-.5*z.square())
        # Cox-de Boor cubic B-splines: retain the same11 coefficient slots.
        # Official sine has12 grid boundaries; degree3 needs15 knots for11 bases.
        degree=self.spline_order
        count=self.grid.shape[1]-1
        knots=self.grid[:,:1]-h*(degree//2)+h*torch.arange(count+degree+1,device=x.device,dtype=x.dtype)[None,:]
        xx=x.unsqueeze(-1)
        b=((xx>=knots[None,:,:-1]) & (xx<knots[None,:,1:])).to(x.dtype)
        for k in range(1,degree+1):
            left=(xx-knots[None,:,:-(k+1)])/(knots[None,:,k:-1]-knots[None,:,:-(k+1)])
            right=(knots[None,:,k+1:]-xx)/(knots[None,:,k+1:]-knots[None,:,1:-k])
            b=left*b[:,:,:-1]+right*b[:,:,1:]
        if b.shape!=(x.shape[0],self.in_features,count):
            raise RuntimeError('B-spline basis shape mismatch')
        return b.contiguous()


def make_spkal(basis):
    if basis=='sine':
        return SPKAL
    class SelectedBasis(BasisSPKAL):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,basis=basis,**kwargs)
    SelectedBasis.__name__='SPKAL'
    return SelectedBasis
