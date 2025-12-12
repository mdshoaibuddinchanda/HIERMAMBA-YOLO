import torch
import torch.nn as nn
from types import SimpleNamespace


class LossReadyModel(nn.Module):
    """Adaptor to satisfy Ultralytics loss expectations across v8/v11 variants."""

    def __init__(self, model):
        super().__init__()
        # If model.model exists and is a container, use model as base; else model is base
        model_attr = getattr(model, "model", None)
        if isinstance(model_attr, (nn.ModuleList, nn.Sequential, list, tuple)):
            base = model
            self.model = list(model_attr) if isinstance(model_attr, (nn.ModuleList, nn.Sequential)) else model_attr
        elif isinstance(model, nn.Module):
            # model itself is the base, try to find .model on it
            base = model
            nested_model = getattr(model, "model", None)
            if isinstance(nested_model, (nn.ModuleList, nn.Sequential, list, tuple)):
                self.model = list(nested_model) if isinstance(nested_model, (nn.ModuleList, nn.Sequential)) else nested_model
            else:
                raise ValueError("LossReadyModel expected model.model to be a non-empty list/tuple/ModuleList")
        else:
            raise TypeError("LossReadyModel expects an nn.Module or an object with a .model container")

        # Register the underlying model so parameters() and device tracking work
        self.base = base
        if not isinstance(self.model, (list, tuple)) or len(self.model) == 0:
            raise ValueError("LossReadyModel expected base.model to be a non-empty list/tuple ending with Detect")

        self.detect = self.model[-1]
        self.args = getattr(model, "args", getattr(base, "args", SimpleNamespace()))
        self.names = getattr(model, "names", getattr(base, "names", None))
        self.nc = getattr(self.detect, "nc", getattr(base, "nc", None))
        self.nm = getattr(self.detect, "nm", getattr(self.detect, "reg_max", 0))

        stride = getattr(self.detect, "stride", None)
        if stride is None:
            stride = torch.tensor([8.0, 16.0, 32.0])
        if not isinstance(stride, torch.Tensor):
            stride = torch.tensor(stride, dtype=torch.float32)
        self.stride = stride
        self.dfl = getattr(self.detect, "dfl", True)

        self.device = self._infer_device(base)

    @staticmethod
    def _infer_device(module: nn.Module):
        params = list(module.parameters())
        if params:
            return params[0].device
        return torch.device("cpu")

    def forward(self, x):
        return self.base(x)


def ensure_loss_ready_model(model):
    """Return a LossReadyModel wrapper if not already wrapped."""
    if isinstance(model, LossReadyModel):
        return model
    return LossReadyModel(model)
