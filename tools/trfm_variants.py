"""TRFM component-ablation variants (used by notebooks 01, 03 and 04).

Each variant removes exactly one part of the Tiny Recovery Fusion Module and keeps everything else
identical, so comparing it with the full TRFM shows what that part contributes:

- TRFM_NoContext : no dilated context branch (only the local-detail branch)
- TRFM_NoGate    : no spatial gate
- TRFM_SumFusion : plain sum of the two branches instead of learnable softmax weights
"""
from ultralytics.nn.modules.trfm import TRFM


class TRFM_NoContext(TRFM):
    def __init__(self, channels, reduction=4):
        super().__init__(channels, reduction)
        del self.context, self.fusion

    def forward(self, x):
        y = self.detail(self.reduce(x))
        return self.expand(self.gate(y)) + x


class TRFM_NoGate(TRFM):
    def __init__(self, channels, reduction=4):
        super().__init__(channels, reduction)
        del self.gate

    def forward(self, x):
        y = self.reduce(x)
        return self.expand(self.fusion(self.detail(y), self.context(y))) + x


class TRFM_SumFusion(TRFM):
    def __init__(self, channels, reduction=4):
        super().__init__(channels, reduction)
        del self.fusion

    def forward(self, x):
        y = self.reduce(x)
        return self.expand(self.gate(self.detail(y) + self.context(y))) + x


VARIANTS = {"TRFM_NoContext": TRFM_NoContext, "TRFM_NoGate": TRFM_NoGate, "TRFM_SumFusion": TRFM_SumFusion}


def register():
    """Make the variants known to Ultralytics' model builder (it looks module names up in tasks.py)."""
    import ultralytics.nn.tasks as tasks
    for name, cls in VARIANTS.items():
        setattr(tasks, name, cls)
