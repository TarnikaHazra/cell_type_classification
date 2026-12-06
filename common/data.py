"""TissueMNIST loading, normalization, GPU-side augmentation and mini-batching."""
import os

import numpy as np
import torch
import torch.nn.functional as F

NPZ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "tissuemnist", "tissuemnist.npz")
MEAN, STD = 0.1020, 0.1000      # training-set pixel mean/std (0-1 scale)
BG = (0.0 - MEAN) / STD         # normalized value of a black pixel, used for padding
NUM_CLASSES = 8
CLASS_NAMES = ["Collecting duct / conn. tubule", "Distal convoluted tubule", "Glomerular endothelial",
               "Interstitial endothelial", "Leukocytes", "Podocytes", "Proximal tubule",
               "Thick ascending limb"]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_splits(device):
    """{'train'|'val'|'test': (uint8 images N x 28 x 28, int64 labels N)}, kept on `device`."""
    d = np.load(NPZ)
    return {s: (torch.from_numpy(d[f"{s}_images"]).to(device),
                torch.from_numpy(d[f"{s}_labels"].ravel().astype(np.int64)).to(device))
            for s in ("train", "val", "test")}


def normalize(x_uint8):
    return ((x_uint8.float() / 255.0 - MEAN) / STD).unsqueeze(1)


def augment(x):
    """Random h-flip, v-flip and transpose (together: all 8 rotations/reflections) + a +/-2 px shift."""
    b, dev = x.shape[0], x.device
    for op in (lambda t: t.flip(3), lambda t: t.flip(2), lambda t: t.transpose(2, 3)):
        mask = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
        x = torch.where(mask, op(x), x)
    pad = F.pad(x, (2, 2, 2, 2), value=BG)
    ar = torch.arange(28, device=dev)
    rows = (torch.randint(0, 5, (b, 1), device=dev) + ar).unsqueeze(2)
    cols = (torch.randint(0, 5, (b, 1), device=dev) + ar).unsqueeze(1)
    return pad[torch.arange(b, device=dev).view(b, 1, 1), 0, rows, cols].unsqueeze(1)


def batches(x, y, batch_size, order):
    """Yield (images, labels) mini-batches in the order given by index tensor `order`."""
    for i in range(0, len(order), batch_size):
        j = order[i:i + batch_size]
        yield x[j], y[j]
