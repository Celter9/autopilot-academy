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


class CameraNet(nn.Module):
    """The camera's network: reads the lanes from the image (perception).

        camera image (3 x 80 x 160)
          -> the same CNN and spatial attention as DriveNet
          -> 5 lane measurements (position, heading, how the road bends at 12, 25, 45 m)
             and how unsure it is about each

    The simulator knows the true values (sensors.lane_truth), so it learns them with
    exact labels. It does not steer: the driving network does that.
    """

    N_OUT = 5

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2, bias=False), nn.BatchNorm2d(24), nn.ReLU())
        self.stage1 = SepBlock(24, 48, 2)
        self.stage2 = SepBlock(48, 96, 2)
        self.stage3 = SepBlock(96, 128, 1)
        self.attn = nn.Conv2d(128, 1, 1)
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 2 * self.N_OUT))

    def forward(self, images):
        """images: (batch, 3, 80, 160) floats."""
        f0 = self.stem(images)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        attn = torch.softmax(self.attn(f3).flatten(1), dim=1)
        pooled = (f3.flatten(2) * attn.unsqueeze(1)).sum(-1)
        out = self.head(pooled)
        return {"lane": out[:, :self.N_OUT], "log_sigma": out[:, self.N_OUT:].clamp(-6, 2),
                "attention": attn.view(-1, *ATTN_SHAPE), "features": (f0, f1, f2, f3), "pooled": pooled}


class DrivePolicy(nn.Module):
    """The driving network: fuses LiDAR and camera measurements and steers.

        LiDAR: 32 ray distances --> ray encoder (1-D convolutions across the fan of rays)
                                --> attention over the rays (which ones matter now)
        camera: 5 lane measurements, and two sensor-health flags (is each sensor working)
          --> fused --> GRU memory --> steering (-1 .. 1) and an uncertainty estimate

    It never sees pixels, so changing how the world looks never requires retraining it.
    """

    N_RAYS, N_LANE, N_EXTRA = 32, 5, 3

    def __init__(self):
        super().__init__()
        import math
        angles = torch.linspace(-80, 80, self.N_RAYS) * math.pi / 180
        self.register_buffer("ray_angle", torch.stack([angles.sin(), angles.cos()]))
        self.ray_conv = nn.Sequential(nn.Conv1d(3, 16, 5, padding=2), nn.ReLU(),
                                      nn.Conv1d(16, 24, 5, padding=2), nn.ReLU())
        self.ray_attn = nn.Conv1d(24, 1, 1)
        self.fuse = nn.Linear(24 + 24 + self.N_LANE + self.N_EXTRA, 64)
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.steer = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))
        self.log_sigma = nn.Linear(64, 1)

    def forward(self, rays, lane, extra, hidden=None):
        """rays: (b, t, 32) closeness 0 (nothing within range) .. 1 (touching);
        lane: (b, t, 5) scaled lane measurements; extra: (b, t, 3) lidar ok, camera ok, speed."""
        b, t, n = rays.shape
        x = torch.cat([rays.reshape(b * t, 1, n), self.ray_angle.expand(b * t, 2, n)], dim=1)
        f = self.ray_conv(x)
        attn = torch.softmax(self.ray_attn(f).squeeze(1), dim=-1)
        pooled = (f * attn.unsqueeze(1)).sum(-1)
        fused = F.relu(self.fuse(torch.cat([pooled, f.max(-1).values, lane.reshape(b * t, -1),
                                            extra.reshape(b * t, -1)], dim=1)))
        memory, hidden = self.gru(fused.view(b, t, -1), hidden)
        dense = F.relu(self.steer[0](memory))
        return {
            "steer": torch.tanh(self.steer[3](self.steer[2](dense))).squeeze(-1),
            "log_sigma": self.log_sigma(memory).squeeze(-1).clamp(-5, 1),
            "hidden": hidden,
            "ray_attention": attn.view(b, t, n),
            "ray_features": f.view(b, t, -1, n),
            "fused": fused.view(b, t, -1),
            "memory": memory,
            "dense": dense,
        }


def to_input(views, device):
    """uint8 images (..., 80, 160, 3) -> normalised float tensor (..., 3, 80, 160)."""
    x = torch.as_tensor(views, device=device)
    return x.movedim(-1, -3).float().div_(255).sub_(0.5)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
