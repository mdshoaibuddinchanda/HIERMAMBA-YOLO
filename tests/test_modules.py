# tests/test_modules.py
import torch
from models.modules import IRDCB, MambaNeXt

def test_irdcb_shape():
    x = torch.randn(2, 64, 80, 80)
    block = IRDCB(64, 128)
    y = block(x)
    assert y.shape == (2, 128, 80, 80)

def test_mambanext_shape():
    x = torch.randn(2, 256, 20, 20)
    block = MambaNeXt(c=256, d_state=16)
    y = block(x)
    assert y.shape == x.shape

def test_mamba_stability():
    x = torch.randn(1, 1024, 512)  # hw=1024, c=512
    from models.modules import Mamba
    m = Mamba(d_model=512)
    y = m(x)
    assert not torch.isnan(y).any(), "Mamba produced NaN"
