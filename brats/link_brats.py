"""Output of prep_brats.py -> the folder layout read by wmh.py: <out>/prep/<split>/{src,tgt,mask,wmh}/<case>.npy, (x, y, z).
src = T1W (t1n), tgt = T1CE (t1c), mask = brain mask: symlinks. wmh = enhancing tumour (seg label 3) as uint8 0/1, written
for val and test only (training reads src and tgt).
Usage: python brats/link_brats.py <prep_brats output> <out>"""
import csv, os, sys
import numpy as np

SRC, OUT = (os.path.abspath(p) for p in sys.argv[1:3])
count = {}
for r in csv.DictReader(open(f"{SRC}/splits/brats_seed42.csv")):
    c, sp = r["case"], r["split"]
    for k, m in (("src", "t1n"), ("tgt", "t1c"), ("mask", "mask")):
        os.makedirs(f"{OUT}/prep/{sp}/{k}", exist_ok=True)
        dst = f"{OUT}/prep/{sp}/{k}/{c}.npy"
        if not os.path.lexists(dst):
            os.symlink(f"{SRC}/prep/{m}/{c}.npy", dst)
    if sp in ("val", "test"):
        os.makedirs(f"{OUT}/prep/{sp}/wmh", exist_ok=True)
        np.save(f"{OUT}/prep/{sp}/wmh/{c}.npy", (np.load(f"{SRC}/prep/seg/{c}.npy") == 3).astype(np.uint8))
    count[sp] = count.get(sp, 0) + 1
print("LINK_DONE", count)
