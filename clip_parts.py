import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np

from features import rolling_mean

import open_clip
import torch

CENTRE_WIDTH = 248

def unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-6)

def distance(E):
    n, i = len(E), np.arange(len(E))
    usual = unit(np.median(E, axis=0, keepdims=True))
    cols = [1 - (E @ usual.T)[:, 0]]
    for r in (10, 30):
        cols.append(1 - (E * unit(rolling_mean(E, r))).sum(axis=1))
    for k in (3, 10, 30):
        cols.append(1 - (E * E[np.maximum(i-k, 0)]).sum(axis=1))
        cols.append(1 - (E * E[np.minimum(i + k, n - 1)]).sum(axis=1))
    return np.column_stack(cols)

def embedding_features(E, pca, duration):
    E = unit(E.astype(np.float32))
    n = len(E)
    P, dist = pca.transform(E).astype(np.float32), distance(E)
    position = np.column_stack([np.arange(n), np.arange(n)[::-1], np.arange(n) / n, np.full(n, duration)])
    return np.hstack([P, rolling_mean(P, 5), rolling_mean(P, 15), np.tile(P[:, :16].mean(axis=0), (n, 1)),
                      dist, rolling_mean(dist, 5), rolling_mean(dist, 15), np.tile(dist.mean(axis=0), (n, 1)),
                      position]).astype(np.float32)

def team_extra(centre, sides, n, duration, pca_centre, pca_sides):
    if centre is None or len(centre) == 0:
        middle = np.full((n, CENTRE_WIDTH), np.nan, np.float32)
    else:
        E = centre[:n].astype(np.float32)
        E = np.vstack([E, np.repeat(E[-1:], n - len(E), axis=0)])
        middle = embedding_features(E, pca_centre, duration)
    S = sides.astype(np.float32)
    S = S[np.minimum(np.arange(n) // 2, len(S) - 1 )]
    return np.hstack([middle, *(embedding_features(S[:, k], pca_sides, duration) for k in (0, 1))])

def load_clip():
    torch.set_num_threads(min(8, os.cpu_count()))
    return open_clip.create_model("ViT-B-32", pretrained="laion2b_s34b_b79k").eval()

def encode_sides(net, frames):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)

    out = []
    with torch.inference_mode():
        for at in range(0, len(frames), 32):
            tiles = [cv2.resize(part, (224, 224), interpolation=cv2.INTER_CUBIC)[..., ::-1]
                     for f in frames[at:at + 32] for part in (f[:, :90], f[:, -90:])]
            x = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float() / 255
            out.append(net.encode_image((x - mean) / std).numpy())
    return np.concatenate(out).astype(np.float16).reshape(-1, 2, 512)