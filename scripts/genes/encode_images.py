#!/usr/bin/env python
"""Turn a colour-MNIST genes dataset into binary codes the existing pipeline can fit.

Trains a convolutional autoencoder with a K-bit binary bottleneck on all
I_1 and I_2 images of a make_color_dataset.py dataset, replaces each image
by its code, and writes the result in the layout run_reinforce_genes.sh
loads (graph=genes-...-dim=K-..., genes_dat.th, genes_ground_truth_bounds.json).
The ground truth is copied unchanged: it is defined on the images.

The method then sees I_1 and I_2 only through their codes. That is valid
for the gene / R questions if the codes keep what the rest of the graph
depends on: I_1's code must carry what the genes respond to and what R
depends on given the genes; I_2's code must carry what R depends on.
Reconstruction alone loses some of it (low-vs-high number at 16 bits), so
the codes are also trained (--aux-weight) to predict OBSERVED columns only:
    code(I_1) -> X, Y, Z          and   code(I_1), X, Y, Z -> R
    code(I_2) -> R                and   code(I_1), code(I_2) -> X, Y, Z
(the last one makes I_2's code keep what the genes changed, including
small changes such as a digit leaning back, whose effect on R is weak).
No hidden attribute is used for training. The hidden attributes are only
used afterwards, for a held-out linear probe reported as a diagnostic.

Seeds: torch.manual_seed(0). cuDNN determinism is not enforced, so on a GPU
re-encoding may not reproduce the codes bit for bit; the paper's codes are
the ones in dat/genes_color_code16.

Usage:
  python scripts/genes/encode_images.py <colour dataset dir> <out root> [--bits 16] [--gpu 0]
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryAE(nn.Module):
    def __init__(self, bits):
        super().__init__()
        self.genes_from_i1 = nn.Linear(bits, 3)
        self.r_from_i1 = nn.Linear(bits + 3, 1)
        self.r_from_i2 = nn.Linear(bits, 1)
        self.genes_from_pair = nn.Sequential(nn.Linear(2 * bits, 64), nn.ReLU(), nn.Linear(64, 3))
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Linear(256, bits),
            # Keeps every bit's logit centred across images: without it the
            # logits drift to one side, the sigmoid saturates and every image
            # gets the same code.
            nn.BatchNorm1d(bits, affine=False))
        self.dec = nn.Sequential(
            nn.Linear(bits, 256), nn.ReLU(), nn.Linear(256, 64 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(32, 3, 4, 2, 1))

    def code(self, x, noise=0.0):
        logits = self.enc(x)
        if noise > 0:   # logistic noise pushes the encoder towards confident bits
            u = torch.rand_like(logits).clamp(1e-6, 1 - 1e-6)
            logits = logits + noise * (torch.log(u) - torch.log1p(-u))
        p = torch.sigmoid(logits)
        return p + ((p > 0.5).float() - p).detach()   # straight-through hard bits

    def forward(self, x, noise=0.0):
        return self.dec(self.code(x, noise))


def to_tensor(images):
    return torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0


def probe_accuracy(codes, labels, device, epochs=600):
    """Held-out balanced accuracy of a small MLP reading each label from the code.

    Nonlinear on purpose: the model that consumes the codes is nonlinear, so
    what matters is whether the information is there, not whether it is
    linearly arranged (a linear probe under-reports rare attributes badly).
    """
    n = len(codes)
    idx = np.random.RandomState(0).permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]
    x = torch.from_numpy(codes).float().to(device)
    y = torch.from_numpy(labels).float().to(device)
    lin = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, y.shape[1])).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=3e-3)
    rate = y[tr].mean(0).clamp(1e-3, 1 - 1e-3)
    for _ in range(epochs):
        loss = F.binary_cross_entropy_with_logits(lin(x[tr]), y[tr], pos_weight=(1 - rate) / rate)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        pred = (lin(x[te]) > 0).float()
    yt = y[te]
    tpr = ((pred == 1) & (yt == 1)).float().sum(0) / (yt == 1).float().sum(0).clamp_min(1)
    tnr = ((pred == 0) & (yt == 0)).float().sum(0) / (yt == 0).float().sum(0).clamp_min(1)
    return ((tpr + tnr) / 2).cpu().numpy()   # balanced accuracy


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset_dir')
    ap.add_argument('out_root')
    ap.add_argument('--bits', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument('--noise', type=float, default=0.0,
                    help="logistic noise on the code logits during training (the logits are batch-normalised"
                         " to unit scale, so noise of 1 already wipes out most of the code)")
    ap.add_argument('--aux-weight', type=float, default=1.0,
                    help="weight of predicting the observed genes / R from the codes (0 = reconstruction only)")
    args = ap.parse_args()
    device = torch.device('cuda:{}'.format(args.gpu) if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)

    dat = np.load(os.path.join(args.dataset_dir, 'genes_color_data.npz'))
    meta = json.load(open(os.path.join(args.dataset_dir, 'genes_color_data_metadata.json')))
    n = len(dat['R'])
    images = np.concatenate([dat['I_1'], dat['I_2']])
    x_all = to_tensor(images)
    genes_obs = torch.from_numpy(np.stack([dat['X'], dat['Y'], dat['Z']], 1).astype(np.float32))
    r_obs = torch.from_numpy(dat['R'].astype(np.float32)).unsqueeze(1)

    ae = BinaryAE(args.bits).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for epoch in range(args.epochs):
        ae.train()
        total = 0.0
        for idx in torch.randperm(n).split(256):     # a batch of ROWS: I_1 and I_2 together
            x1, x2 = x_all[idx].to(device), x_all[idx + n].to(device)
            z1, z2 = ae.code(x1, noise=args.noise), ae.code(x2, noise=args.noise)
            loss = (F.binary_cross_entropy_with_logits(ae.dec(z1), x1)
                    + F.binary_cross_entropy_with_logits(ae.dec(z2), x2))
            if args.aux_weight > 0:
                g, r = genes_obs[idx].to(device), r_obs[idx].to(device)
                loss = loss + args.aux_weight * (
                    F.binary_cross_entropy_with_logits(ae.genes_from_i1(z1), g)
                    + F.binary_cross_entropy_with_logits(ae.r_from_i1(torch.cat([z1, g], 1)), r)
                    + F.binary_cross_entropy_with_logits(ae.r_from_i2(z2), r)
                    + F.binary_cross_entropy_with_logits(ae.genes_from_pair(torch.cat([z1, z2], 1)), g))
            opt.zero_grad(); loss.backward(); opt.step()
            total += float(loss) * len(idx)
        print("  epoch {:>2}: loss {:.4f}".format(epoch, total / n), flush=True)

    ae.eval()
    with torch.no_grad():
        codes = torch.cat([ae.code(b.to(device)).cpu() for b in x_all.split(4096)]).numpy().astype(np.uint8)
    c1, c2 = codes[:n], codes[n:]
    acc1 = probe_accuracy(c1, dat['hidden_code_I_1'][:, :3].astype(np.float32), device)
    acc2 = probe_accuracy(c2, dat['hidden_code_I_2'][:, :4].astype(np.float32), device)
    print("  code -> attribute, MLP probe balanced accuracy on held-out rows (0.5 = no information)")
    print("    I_1: slanted {:.3f}  red {:.3f}  low number {:.3f}".format(*acc1))
    print("    I_2: slanted {:.3f}  red {:.3f}  low number {:.3f}  leans back {:.3f}".format(*acc2))
    print("  distinct codes: I_1 {}  I_2 {}".format(len(np.unique(c1, axis=0)), len(np.unique(c2, axis=0))))


    out_dir = os.path.join(args.out_root, meta['regime'],
                           "graph=genes-n_samples={}-dim={}-trial_index={}".format(n, args.bits, meta['trial_index']))
    os.makedirs(out_dir, exist_ok=True)
    col = lambda a: torch.from_numpy(np.asarray(a, dtype=np.uint8).reshape(n, -1))
    torch.save({'I_1': col(c1), 'X': col(dat['X']), 'Y': col(dat['Y']), 'Z': col(dat['Z']),
                'I_2': col(c2), 'R': col(dat['R'])}, os.path.join(out_dir, 'genes_dat.th'))
    shutil.copy(os.path.join(args.dataset_dir, 'genes_color_ground_truth_bounds.json'),
                os.path.join(out_dir, 'genes_ground_truth_bounds.json'))
    torch.save(ae.state_dict(), os.path.join(out_dir, 'autoencoder.pt'))
    with open(os.path.join(out_dir, 'genes_data_metadata.json'), 'w') as fp:
        json.dump({'source': os.path.abspath(args.dataset_dir), 'bits': args.bits, 'regime': meta['regime'],
                   'aux_weight': args.aux_weight,
                   'probe_accuracy_I_1': dict(zip(('slanted', 'red', 'low_number'), map(float, acc1))),
                   'probe_accuracy_I_2': dict(zip(('slanted', 'red', 'low_number', 'leans_back'), map(float, acc2)))},
                  fp, indent=2)

    # reconstructions for inspection
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        with torch.no_grad():
            rec = torch.sigmoid(ae(x_all[:12].to(device))).cpu().permute(0, 2, 3, 1).numpy()
        fig, axes = plt.subplots(2, 12, figsize=(12, 2.3))
        for k in range(12):
            axes[0, k].imshow(images[k]); axes[1, k].imshow(rec[k])
            for a in axes[:, k]:
                a.set_xticks([]); a.set_yticks([])
        axes[0, 0].set_ylabel('image', fontsize=8); axes[1, 0].set_ylabel('from code', fontsize=8)
        fig.suptitle('{}-bit codes: original I_1 (top) and decoded (bottom)'.format(args.bits), fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, 'reconstructions.png'), dpi=120); plt.close(fig)
    except ImportError:
        pass
    print("  -> {}".format(out_dir))


if __name__ == '__main__':
    main()
