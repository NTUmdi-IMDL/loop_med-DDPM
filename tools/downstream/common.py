"""Helpers shared by the downstream segmentation scripts."""
import glob, json, os
import numpy as np


def cases(root, split):
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(f"{root}/prep/{split}/meta/*.json"))


def meta(root, split, case):
    return json.load(open(f"{root}/prep/{split}/meta/{case}.json"))


def load_pred(pred_dir, case, shape=None):
    v = np.load(f"{pred_dir}/{case}.npy").astype(np.float32)
    if shape is not None:
        assert v.shape == tuple(shape), (case, v.shape, shape)
    return v
