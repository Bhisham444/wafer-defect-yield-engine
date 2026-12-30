import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = [
    "none",
    "Edge-Ring",
    "Edge-Loc",
    "Center",
    "Loc",
    "Scratch",
    "Random",
    "Donut",
    "Near-full",
]

ROOT_CAUSE_MAP = {
    "none": "Healthy wafer — no tool intervention needed.",
    "Edge-Ring": "Likely Etch / CVD chamber edge gas-flow or temperature non-uniformity.",
    "Edge-Loc": "Check wafer edge clamping, chuck alignment, or edge bead removal.",
    "Center": "Check photoresist spin-coating nozzle or center gas distribution.",
    "Loc": "Localized particle cluster or localized lithography focus issue.",
    "Scratch": "Check robotic wafer-handling arm or CMP polishing pad immediately.",
    "Random": "Broad cleanroom particle contamination or chemical bath purity drift.",
    "Donut": "Check radial thermal annealing profile or RF plasma uniformity.",
    "Near-full": "Severe process / recipe failure — halt tool lot immediately.",
}


class WaferCNN(nn.Module):
    def __init__(self, num_classes: int = 9):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


def to_3ch_tensor(wafer_grid: np.ndarray) -> torch.Tensor:
    grid = torch.from_numpy(wafer_grid.astype(np.int64))
    return F.one_hot(grid, num_classes=3).permute(2, 0, 1).float().unsqueeze(0)


def predict_with_gradcam(model: WaferCNN, wafer_grid: np.ndarray, temperature: float = 0.7741):
    model.eval()
    acts, grads = [], []

    h1 = model.block4.register_forward_hook(lambda m, inp, out: acts.append(out.detach()))
    h2 = model.block4.register_full_backward_hook(lambda m, gin, gout: grads.append(gout[0].detach()))

    x = to_3ch_tensor(wafer_grid)
    t0 = time.perf_counter()
    logits = model(x)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = torch.softmax(logits / temperature, dim=1).squeeze(0).detach().numpy()
    pred_idx = int(logits.argmax(dim=1).item())

    model.zero_grad()
    logits[0, pred_idx].backward()

    h1.remove()
    h2.remove()

    A = acts[0]
    G = grads[0]
    weights = G.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * A).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=wafer_grid.shape, mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().detach().numpy()
    cam_np = cam_np / (cam_np.max() + 1e-8)

    return probs, pred_idx, cam_np, latency_ms


def compute_ewma(values: np.ndarray, lam: float = 0.3) -> np.ndarray:
    ewma = np.zeros(len(values), dtype=np.float64)
    if len(values) == 0:
        return ewma
    ewma[0] = float(values[0])
    for i in range(1, len(values)):
        ewma[i] = lam * float(values[i]) + (1.0 - lam) * ewma[i - 1]
    return ewma
