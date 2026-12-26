# BraTS: T1W → T1CE

The model, loss and sampler of [`wmh.py`](../wmh.py), unchanged, on the BraTS 2023 GLI training set (1251 cases), with a job
queue for long runs on a Linux GPU server. The data are not included; get them from
[Synapse](https://www.synapse.org/brats2023) and unpack the cases into one folder.

| File | Content |
|---|---|
| `prep_brats.py` | Fixed crop to 192 × 224 × 160, intensities to [−1, 1], split by patient (seed 42) |
| `link_brats.py` | Folder layout read by `wmh.py`: T1W as source, T1CE as target, enhancing tumour as lesion mask |
| `train.py` | Training and ablations (no loop, one loop, no auxiliary loss, no Haar transform) |
| `eval.py` | Five steps from pure noise (`--steps` for others); MAE, PSNR, SSIM and MAE over the enhancing tumour |
| `fig_steps.py` | Figure of the metrics versus the number of steps |
| `brats_seed42.csv` | The split, as written by `prep_brats.py` |
| `runner.sh`, `watchdog.sh` | Job queue of one GPU; restarts after a crash or a stall and resumes from `last.pt` |
| `queue_0.txt` | Example queue for GPU 0 |

```bash
python brats/prep_brats.py <folder with the BraTS-GLI-* cases> data/brats
python brats/link_brats.py data/brats data/data_brats

# one run
python brats/train.py --name base_s42 --data data/data_brats --out runs/brats/ckpt --seed 42
python brats/eval.py runs/brats/ckpt/base_s42/<run>/ema.pt runs/brats/eval/base_s42_test.csv data/data_brats test

# all jobs of queue_0.txt on GPU 0; progress in runs/brats/watchdog.log
DATA=data/data_brats nohup bash brats/watchdog.sh 0 > /dev/null 2>&1 &
```

Settings: 200k iterations, learning rate 10<sup>−4</sup> → 10<sup>−5</sup> (cosine), batch size 1. Each step takes a random
crop of 96 of the 160 slices. `ema.pt` holds the EMA weights of the last step, `best.pt` those with the lowest validation
denoising loss. PSNR here uses intensities in [0, 1] and is not comparable with the WMH values.
