# import torch
# import torch.nn as nn

# from .conv import Conv
# #Learnable Fusion
# class LearnableFusion(nn.Module):

#     def __init__(self):
#         super().__init__()

#         self.weight = nn.Parameter(torch.ones(2))

#     def forward(self, x1, x2):

#         w = torch.softmax(self.weight, dim=0)

#         return w[0] * x1 + w[1] * x2
# class LearnableFusion1(nn.Module):
#     """
#     Adaptive weighted fusion of two feature maps.
#     """

#     def __init__(self):
#         super().__init__()

#         self.alpha = nn.Parameter(torch.tensor(1.0))
#         self.beta = nn.Parameter(torch.tensor(1.0))

#     def forward(self, x1, x2):

#         w1 = torch.sigmoid(self.alpha)
#         w2 = torch.sigmoid(self.beta)

#         return w1 * x1 + w2 * x2
# #Spatial Gate
# class SpatialGate(nn.Module):
#     """
#     Lightweight spatial refinement.
#     """

#     def __init__(self, channels):
#         super().__init__()

#         self.conv = Conv(channels, channels, k=1)

#         self.sigmoid = nn.Sigmoid()

#     def forward(self, x):

#         gate = self.sigmoid(self.conv(x))

#         return x * gate
# #TRFM Model    
# class TRFM(nn.Module):
#     """
#     Tiny Recovery Fusion Module (TRFM)

#     Designed to enhance tiny-object feature representation
#     while keeping computational overhead low.
#     """

#     def __init__(self, channels):

#         super().__init__()

#         # Initial feature mixing
#         self.pre = Conv(channels, channels, k=1)

#         # Detail branch
#         self.detail = Conv(channels, channels, k=3)

#         # Context branch
#         self.context = Conv(channels, channels, k=3, d=2)

#         # Adaptive fusion
#         self.fusion = LearnableFusion()

#         # Spatial refinement
#         self.gate = SpatialGate(channels)

#     def forward(self, x):

#         identity = x

#         x = self.pre(x)

#         detail = self.detail(x)

#         context = self.context(x)

#         x = self.fusion(detail, context)

#         x = self.gate(x)

#         return x + identity

import torch
import torch.nn as nn

from .conv import Conv


class LearnableFusion(nn.Module):
    """
    Adaptive learnable fusion for detail and context branches.
    """

    def __init__(self, n=2):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n, dtype=torch.float32))

    def forward(self, *xs):
        w = torch.softmax(self.weight, dim=0)
        out = 0
        for i, x in enumerate(xs):
            out = out + w[i] * x
        return out


class SpatialGate(nn.Module):
    """
    Lightweight spatial attention gate.
    """

    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        gate = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * gate


class TRFM(nn.Module):
    """
    Tiny Recovery Fusion Module (TRFM)

    Lightweight version for tiny-object feature recovery.

    Main idea:
    - Reduce channel dimension internally.
    - Preserve local tiny-object details using depthwise convolution.
    - Add wider context using dilated depthwise convolution.
    - Fuse both branches adaptively.
    - Refine spatially.
    - Use residual connection.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()

        hidden = max(channels // reduction, 16)

        self.reduce = Conv(channels, hidden, k=1)

        self.detail = Conv(hidden, hidden, k=3, g=hidden)

        self.context = Conv(hidden, hidden, k=3, g=hidden, d=2)

        self.fusion = LearnableFusion(n=2)

        self.gate = SpatialGate(kernel_size=7)

        self.expand = Conv(hidden, channels, k=1)

    def forward(self, x):
        identity = x

        x = self.reduce(x)

        detail = self.detail(x)
        context = self.context(x)

        x = self.fusion(detail, context)
        x = self.gate(x)
        x = self.expand(x)

        return x + identity












