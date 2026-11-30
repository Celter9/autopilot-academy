"""DriveNet: the network that learns to steer from camera images.

    camera image (3 x 80 x 160)
      -> CNN: a stem and three residual stages built from separable convolutions
      -> spatial attention: scores every part of the image and pools by those scores
      -> GRU memory: carries context from the last moments
      -> steering (-1 left .. 1 right) and an uncertainty estimate
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGES = ("stem", "stage1", "stage2", "stage3")
ATTN_SHAPE = (10, 20)


class SepBlock(nn.Module):
    """Residual block of depthwise-separable convolutions (the Xception / MobileNet idea).

    A separable convolution filters each channel on its own, then mixes channels with
    a 1x1 convolution: far fewer weights than a normal 3x3 convolution. The skip
    connection (the ResNet idea) lets gradients flow straight through.
    """

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.dw1 = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.pw1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.dw2 = nn.Conv2d(cout, cout, 3, 1, 1, groups=cout, bias=False)
        self.pw2 = nn.Conv2d(cout, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        if stride == 1 and cin == cout:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.bn1(self.pw1(self.dw1(x))))
        y = self.bn2(self.pw2(self.dw2(y)))
        return F.relu(y + self.skip(x))


class DriveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2, bias=False), nn.BatchNorm2d(24), nn.ReLU())
        self.stage1 = SepBlock(24, 48, 2)      # 20 x 40
        self.stage2 = SepBlock(48, 96, 2)      # 10 x 20
        self.stage3 = SepBlock(96, 128, 1)     # 10 x 20
        self.attn = nn.Conv2d(128, 1, 1)
        self.gru = nn.GRU(128, 128, batch_first=True)
        self.steer = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
        self.log_sigma = nn.Linear(128, 1)

    def forward(self, frames, hidden=None):
        """frames: (batch, time, 3, 80, 160) floats. Returns a dict of everything the app shows."""
        b, t = frames.shape[:2]
        f0 = self.stem(frames.flatten(0, 1))
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        attn = torch.softmax(self.attn(f3).flatten(1), dim=1)
        pooled = (f3.flatten(2) * attn.unsqueeze(1)).sum(-1)
        memory, hidden = self.gru(pooled.view(b, t, -1), hidden)
        dense = F.relu(self.steer[0](memory))
        return {
            "steer": torch.tanh(self.steer[3](self.steer[2](dense))).squeeze(-1),
            "pooled": pooled.view(b, t, -1),
            "memory": memory,
            "dense": dense,
            "log_sigma": self.log_sigma(memory).squeeze(-1).clamp(-5, 1),
            "hidden": hidden,
            "attention": attn.view(b, t, *ATTN_SHAPE),
            "features": (f0, f1, f2, f3),
        }


def to_input(views, device):
    """uint8 images (..., 80, 160, 3) -> normalised float tensor (..., 3, 80, 160)."""
    x = torch.as_tensor(views, device=device)
    return x.movedim(-1, -3).float().div_(255).sub_(0.5)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
