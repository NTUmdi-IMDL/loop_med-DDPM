"""nnU-Net fingerprint, planning and 3d_fullres preprocessing for dataset 601, without the integrity check.

The integrity check is skipped because wmh_to_native.py writes every image and label with the same affine.
If a step hangs, a traceback of every thread is written to the log every 10 minutes.
"""
import argparse, faulthandler, sys

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--np", type=int, default=4)
    a = ap.parse_args()
    faulthandler.dump_traceback_later(600, repeat=True, file=sys.stdout)
    from nnunetv2.experiment_planning.plan_and_preprocess_api import extract_fingerprints, plan_experiments, preprocess
    print("fingerprint", flush=True)
    extract_fingerprints([601], num_processes=a.np, check_dataset_integrity=False, clean=True, verbose=True)
    print("plan", flush=True)
    plan_experiments([601])
    print("preprocess", flush=True)
    preprocess([601], configurations=("3d_fullres",), num_processes=(a.np,))
    faulthandler.cancel_dump_traceback_later()
    print("plan done", flush=True)
