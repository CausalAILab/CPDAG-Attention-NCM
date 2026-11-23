"""MNIST helpers for the colour-MNIST data generator.

  * downloading MNIST (train / test, images and labels)
  * Morpho-MNIST operations on a digit's strokes: standardise posture and
    thickness, lean by a fixed angle, measure the slant
  * the digit classifier that reads the number off an image (trained once
    and cached next to the MNIST files)

Requires numpy, scipy, scikit-image, Morpho-MNIST, and torch (CPU is fine).
"""
import gzip
import os
import urllib.request
import warnings

import numpy as np
from scipy import ndimage

warnings.filterwarnings('ignore')
from morphomnist import morpho, perturb  # noqa: E402
from skimage import transform  # noqa: E402

SCALE = 4             # sub-pixel factor for the morphology
SLANT = 0.50          # rad, the slant defect; straighten applies the opposite lean
TAU_SLANT = 0.30      # measured slant above -> slanted; below -TAU_SLANT -> leans back

_MNIST = 'https://ossci-datasets.s3.amazonaws.com/mnist/{}'


def load_mnist(directory, split='train'):
    """(images (n, 28, 28) uint8, labels (n,) uint8), downloaded to ``directory`` on first use."""
    os.makedirs(directory, exist_ok=True)
    prefix = 'train' if split == 'train' else 't10k'
    out = []
    for kind, offset in (('images-idx3-ubyte.gz', 16), ('labels-idx1-ubyte.gz', 8)):
        path = os.path.join(directory, '{}-{}'.format(prefix, kind))
        if not os.path.isfile(path):
            urllib.request.urlretrieve(_MNIST.format(os.path.basename(path)), path)
        with gzip.open(path, 'rb') as fh:
            out.append(np.frombuffer(fh.read(), np.uint8, offset=offset))
    return out[0].reshape(-1, 28, 28), out[1]


# --------------------------------------------------------------------------
# Morpho-MNIST stroke operations
# --------------------------------------------------------------------------

def sharp_morph(img):
    """Morpho-MNIST morphology of a grayscale digit, thresholded at its intensity mass."""
    up = transform.pyramid_expand(img, upscale=SCALE, order=3, channel_axis=None)
    lo, hi = up.min(), up.max()
    v = np.sort(up.ravel())[::-1][int(np.clip(round(up.sum()), 1, up.size - 1)) - 1]
    t = float(np.clip((v - lo) / max(hi - lo, 1e-9), 0.05, 0.95))
    return morpho.ImageMorphology(img, t, SCALE)


class SetThickness:
    """Set the stroke thickness by an exact-radius dilation / erosion.

    (morphomnist.perturb.SetThickness rounds the radius down to a whole
    hi-res pixel, which leaves the result up to 0.5 px off target.)
    """

    def __init__(self, target):
        self.target = target

    def __call__(self, m):
        r = m.scale * (self.target - m.median_thickness) / 2.0
        if r >= 0:
            return ndimage.distance_transform_edt(~m.binary_image) <= r
        return m.distance_map > -r


class Lean(perturb.LinearDeformation):
    """Shear by a fixed angle, whatever the current slant (positive leans like the slant defect)."""

    def __init__(self, slant_rad):
        self.delta = -np.tan(slant_rad)

    def _get_matrix(self, moments, morph):
        return np.array([[1.0, -self.delta], [0.0, 1.0]])


def apply_ops(img, ops):
    """Apply Morpho-MNIST operations in turn to a grayscale digit."""
    m = sharp_morph(img)
    out = None
    for op in ops:
        out = m.downscale(np.asarray(op(m), dtype=float))
        m = morpho.ImageMorphology(out, 0.5, SCALE)
    if out is None:
        out = m.downscale(m.binary_image.astype(float))
    return out


def standardise(digit, thickness):
    """Upright posture and a fixed stroke thickness (px)."""
    return apply_ops(digit, [perturb.SetSlant(0.0), SetThickness(thickness), SetThickness(thickness)])


def measure_slant(stroke):
    """Slant angle (rad) from the second moments of the strokes."""
    m = sharp_morph(stroke)
    return float(np.arctan(-morpho.ImageMoments(m.binary_image).horizontal_shear))


# --------------------------------------------------------------------------
# Digit classifier (reads the number from the pixels)
# --------------------------------------------------------------------------

def _digit_net():
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3), nn.ReLU(), nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Dropout(0.25), nn.Flatten(), nn.Linear(64 * 12 * 12, 128), nn.ReLU(),
        nn.Dropout(0.5), nn.Linear(128, 10))


def _augment(x, torch):
    """Random slant (either way) and stroke width, so the classifier sees what we render."""
    import torch.nn.functional as F
    n = x.shape[0]
    shear = (torch.rand(n) * 1.4 - 0.7)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, 0, 1] = torch.tan(shear)
    x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), align_corners=False)
    thicker = torch.rand(n) < 0.5
    x[thicker] = F.max_pool2d(x[thicker], 3, 1, 1)
    return x


def load_classifier(path, mnist_dir):
    """Load the digit classifier from ``path``, training it (4 epochs, seed 0) if missing."""
    import torch
    net = _digit_net()
    if os.path.isfile(path):
        net.load_state_dict(torch.load(path, map_location='cpu'))
        return net.eval()
    print("  training digit classifier -> {}".format(path), flush=True)
    xs, ys = load_mnist(mnist_dir, 'train')
    x = torch.from_numpy(xs).float().unsqueeze(1) / 255.0
    y = torch.from_numpy(ys.astype(np.int64))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    torch.manual_seed(0)
    for epoch in range(4):
        net.train()
        for idx in torch.randperm(len(x)).split(256):
            loss = torch.nn.functional.cross_entropy(net(_augment(x[idx], torch)), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    xt, yt = load_mnist(mnist_dir, 'test')
    pred = classify(net, xt)
    print("  classifier test accuracy {:.4f}".format((pred == yt).mean()), flush=True)
    torch.save(net.state_dict(), path)
    return net


def classify(net, gray):
    """Predicted digit class for each grayscale image."""
    import torch
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(gray)).float().unsqueeze(1) / 255.0
        return np.concatenate([net(b).argmax(1).numpy() for b in x.split(4096)])
