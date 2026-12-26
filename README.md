# Few-Step Wavelet Diffusion with a Looped Transformer for Lightweight 3D MRI Translation

Code for "Few-Step Wavelet Diffusion with a Looped Transformer for Lightweight 3D MRI Translation" (Chia-Hsuan Chang,
Shao-Yang Hung, Zolnamar Dorjsembe, Furen Xiao), submitted to IEEE EMBC 2027.

3D diffusion models can synthesise a missing MRI sequence, but each of their many sampling steps evaluates a large
network on the whole volume. We reduce both the number of network evaluations (NFE) and the cost of one evaluation.
The network operates on the coefficients of a single-level orthonormal 3D Haar transform, which halves each spatial
dimension; because the transform is orthonormal, this is equivalent to diffusion on the Haar coefficients. A compact
3D U-Net predicts the clean image, and a looped transformer, one block applied four times with shared weights,
attends over all tokens at the 1/8 decoder scale. Sampling starts from Gaussian noise and takes five steps; the start
and the number of steps were fixed on the validation scans. On T1W → FLAIR translation (MICCAI WMH 2017, 110 test scans), the model needs 0.22 s and 0.7 GiB per volume
on a consumer GPU. The same model, loss and sampler were also trained for T1W → T1CE translation on BraTS (126 test scans).

<p align="center"><img src="assets/fig1_overview.png" alt="Overview of the model" width="100%"></p>

<p align="center"><a href="#synthetic-samples">Samples</a> · <a href="#results">Results</a> (<a href="#wmh-2017-t1w--flair">WMH</a>, <a href="#brats-t1w--t1ce">BraTS</a>) · <a href="#baselines">Baselines</a> · <a href="#usage">Usage</a> (<a href="#2-data">data</a>, <a href="#3-training">training</a>, <a href="#4-pretrained-checkpoints">checkpoints</a>, <a href="#5-evaluation">evaluation</a>, <a href="#6-numbers-and-figures-of-the-paper">figures</a>) · <a href="#citation">Citation</a></p>

## Synthetic samples

**T1W → FLAIR** (WMH 2017): the test case with the lowest error of our model (seed 42, five steps), in sagittal,
coronal and axial views.

<table>
  <tr><th align="center">Input T1W</th><th align="center">Real FLAIR</th></tr>
  <tr><td><img src="assets/demo/t1w2flair_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/t1w2flair_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">Ours (synthetic FLAIR, 0.22 s)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/t1w2flair_ours.gif" alt="ours" width="100%"></td><td><img src="assets/demo/t1w2flair_error.gif" alt="error" width="100%"></td></tr>
</table>

FLAIR in units of its 95th percentile (0–1.3); error map 0–0.8. Made with
[`paper/make_demo_gifs.py`](paper/make_demo_gifs.py).

**T1W → T1CE** (BraTS): the test case with the lowest error of our model (seed 42, five steps), in sagittal, coronal and
axial views.

<table>
  <tr><th align="center">Input T1W</th><th align="center">Real T1CE</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_input.gif" alt="input" width="100%"></td><td><img src="assets/demo/t1w2t1ce_real.gif" alt="real" width="100%"></td></tr>
  <tr><th align="center">Ours (synthetic T1CE, 0.73 s)</th><th align="center">Absolute error</th></tr>
  <tr><td><img src="assets/demo/t1w2t1ce_ours.gif" alt="ours" width="100%"></td><td><img src="assets/demo/t1w2t1ce_error.gif" alt="error" width="100%"></td></tr>
</table>

T1CE on the [0, 1] scale of the evaluation; error map 0–0.5. Case BraTS-GLI-00285-000. Time on one A40.

## Results

### WMH 2017, T1W → FLAIR

WMH 2017 test set (110 scans, five scanners, two of them not seen in training). Image metrics inside the head mask,
FLAIR in units of its 95th percentile. Ours: mean ± SD over three training seeds. Cost per volume on one RTX 5070.

<table>
  <tr><th width="150" align="left">Method</th><th width="80" align="center">Params (M)</th><th width="60" align="center">NFE</th><th width="80" align="center">TFLOPs</th><th width="80" align="center">Time (s)</th><th width="110" align="center">MAE ↓</th><th width="110" align="center">PSNR (dB) ↑</th><th width="110" align="center">SSIM ↑</th><th width="110" align="center">Lesion MAE ↓</th></tr>
  <tr><td align="left">Med&#8209;DDPM</td><td align="center">39.8</td><td align="center">226</td><td align="center">1,119</td><td align="center">48.7</td><td align="center">0.1146</td><td align="center">25.53</td><td align="center">0.705</td><td align="center">0.254</td></tr>
  <tr><td align="left">cWDM</td><td align="center"><b>20.4</b></td><td align="center">1000</td><td align="center">1,827</td><td align="center">109.8</td><td align="center">0.1114</td><td align="center">25.76</td><td align="center">0.721</td><td align="center">0.206</td></tr>
  <tr><td align="left">AsynDiff</td><td align="center">365.3</td><td align="center">154*</td><td align="center">232</td><td align="center">19.0†</td><td align="center">0.1180</td><td align="center">25.23</td><td align="center">0.686</td><td align="center">0.229</td></tr>
  <tr><td align="left"><b>Ours</b></td><td align="center">22.3</td><td align="center"><b>5</b></td><td align="center"><b>5.5</b></td><td align="center"><b>0.22</b></td><td align="center"><b>0.0993</b> ± 0.0004</td><td align="center"><b>26.49</b> ± 0.03</td><td align="center"><b>0.748</b> ± 0.0003</td><td align="center"><b>0.204</b> ± 0.005</td></tr>
</table>

\* AsynDiff runs a 3D vision transformer on overlapping 80³ patches: nine network evaluations per patch (four Heun steps
and one Euler step), 17.1 patches per volume on average. † Measured on an A100 GPU.

- Peak inference memory: 0.7 GiB (Med-DDPM 3.0 GiB, cWDM 1.6 GiB).
- Against a re-run of Med-DDPM with its own protocol (226 steps, 25.50 dB), our model had a higher PSNR in 98% of the
  test cases and a lower lesion MAE in 74% (paired Wilcoxon, p < 0.001 for both).
- PSNR and SSIM were higher than those of Med-DDPM on all five scanners, including the two unseen ones.
- Per case (seed 42), our model had a lower MAE and a higher PSNR and SSIM than each baseline in at least 102 of the
  110 cases (p < 1e-14). Its lesion MAE was lower than that of Med-DDPM in 90 cases and that of AsynDiff in 68, and
  similar to that of cWDM (p = 0.54).
- Few steps alone do not explain the gain: Med-DDPM with five steps from its own start costs 24.8 TFLOPs and reaches
  25.67 dB and a lesion MAE of 0.296; our model was better in 85% of the cases for PSNR and 76% for lesion MAE
  (p < 1e-13).

**Ablation of the loop module (WMH 2017 only).** Each part of the module removed in turn, three seeds each, same protocol:

<table>
  <tr><th width="230" align="left">Variant</th><th width="90" align="center">MAE ↓</th><th width="100" align="center">PSNR (dB) ↑</th><th width="90" align="center">SSIM ↑</th><th width="100" align="center">Lesion MAE ↓</th><th width="110" align="center">GFLOPs / NFE</th></tr>
  <tr><td align="left"><b>Full model</b> (R = 4)</td><td align="center"><b>0.0993</b></td><td align="center"><b>26.49</b></td><td align="center"><b>0.748</b></td><td align="center"><b>0.204</b></td><td align="center">1,097</td></tr>
  <tr><td align="left">Block applied once (<code>--loops 1</code>)</td><td align="center">0.1000</td><td align="center">26.45</td><td align="center">0.747</td><td align="center">0.207</td><td align="center">1,055</td></tr>
  <tr><td align="left">No auxiliary loss (<code>--aux-weight 0</code>)</td><td align="center">0.1015</td><td align="center">26.37</td><td align="center">0.743</td><td align="center">0.216</td><td align="center">1,097</td></tr>
  <tr><td align="left">No loop module (<code>--place none</code>)</td><td align="center">0.1008</td><td align="center">26.40</td><td align="center">0.744</td><td align="center">0.208</td><td align="center">1,041</td></tr>
</table>

Paired Wilcoxon tests on case means over the three seeds (110 test cases):

- No loop module: the full model had better PSNR, SSIM and MAE in 81%, 87% and 86% of the cases (p < 1e-10) and for
  each seed; lesion MAE p = 0.07.
- No auxiliary loss: the full model was better on all four metrics in 74–87% of the cases (p < 1e-7) and for each seed.
- Block applied once: looping it four times was better in 60–66% of the cases for MAE, PSNR and SSIM (p < 0.005);
  lesion MAE p = 0.06.

**Start and number of steps.** Fixed on the six validation cases before testing (mean of three seeds). Starting later in
the schedule gave better results, up to pure noise at t = 249. From pure noise, the lesion MAE was 0.206 (1 step),
0.192 (5 steps) and 0.192 (25 steps); the PSNR 27.90, 27.55 and 27.00 dB.

**cWDM cost.** We used a base width of 32 (20.4M parameters, 1.83 TFLOPs per evaluation). The official width of 64 has
81.5M parameters and 7.17 TFLOPs per evaluation at the same input size, so the table understates its cost.

<details>
<summary>WMH: qualitative results and the effect of the number of sampling steps</summary>
<br>
<p align="center"><img src="assets/fig2_qualitative.png" alt="Two test cases" width="100%"></p>

Two test cases, chosen by rule: the case whose PSNR is closest to the median (top) and the case with the most lesion
voxels (bottom). Blue contour: lesion annotation. Numbers: PSNR of the volume. Right: error maps of cWDM (best
baseline) and ours.

<p align="center"><img src="assets/fig3_cost_steps.png" alt="Cost and number of steps" width="55%"></p>

(a) PSNR versus computation per volume. (b, c) PSNR and lesion MAE versus the number of sampling steps. One step gives
the highest PSNR but also the highest lesion MAE; five steps lower the lesion MAE from 0.220 to 0.204.

</details>

### BraTS, T1W → T1CE

BraTS test set (126 scans; split by patient). Image metrics inside the brain mask, on the [0, 1] intensity scale (data
range 1), so the values are not comparable with those of WMH. Tumour MAE: enhancing tumour, present in 124 of the 126
scans. Ours: one training seed (42).

<table>
  <tr><th width="150" align="left">Method</th><th width="60" align="center">NFE</th><th width="110" align="center">MAE ↓</th><th width="110" align="center">PSNR (dB) ↑</th><th width="110" align="center">SSIM ↑</th><th width="120" align="center">Tumour MAE ↓</th></tr>
  <tr><td align="left">Med&#8209;DDPM*</td><td align="center">226</td><td align="center">0.114</td><td align="center">16.95</td><td align="center">0.505</td><td align="center">0.262</td></tr>
  <tr><td align="left">JiR*</td><td align="center"><b>1</b></td><td align="center">0.116</td><td align="center">17.43</td><td align="center">0.584</td><td align="center"><b>0.226</b></td></tr>
  <tr><td align="left">VolDiT*</td><td align="center"><b>1</b></td><td align="center">0.100</td><td align="center">17.92</td><td align="center">0.566</td><td align="center">0.260</td></tr>
  <tr><td align="left"><b>Ours</b></td><td align="center">5</td><td align="center"><b>0.095</b></td><td align="center"><b>18.74</b></td><td align="center"><b>0.659</b></td><td align="center">0.258</td></tr>
</table>

\* One-to-three models: one network receives any one of the four BraTS modalities and predicts the other three; only the
T1CE output from the T1W input is scored. Our model was trained for T1W → T1CE alone.

- Per case, our model had a higher PSNR than each baseline in at least 84 of the 126 scans (paired Wilcoxon, p < 1e-5)
  and a higher SSIM in at least 106 (p < 1e-16). Its MAE was also lower (p < 1e-4 against Med-DDPM and JiR, p = 0.016
  against VolDiT).
- In the enhancing tumour, JiR had the lowest error (p < 1e-9). Ours did not differ significantly from Med-DDPM
  (p = 0.49) or VolDiT (p = 0.93). None of the models reliably recovers the enhancing rim, which is hardly visible in
  the T1W input.
- Our model takes 0.73 s and 2.2 GiB per volume (160 × 192 × 224) on one A40.

**Number of steps.** Five steps were kept from WMH. On the 125 BraTS validation scans, fewer steps gave a higher PSNR and
a lower tumour MAE, unlike on WMH, where one step gave the highest lesion MAE:

<table>
  <tr><th width="150" align="left">Steps</th><th width="90" align="center">1</th><th width="90" align="center">2</th><th width="90" align="center">3</th><th width="90" align="center">5</th><th width="90" align="center">10</th><th width="90" align="center">20</th></tr>
  <tr><td align="left">PSNR (dB) ↑</td><td align="center"><b>19.32</b></td><td align="center">19.30</td><td align="center">19.24</td><td align="center">19.06</td><td align="center">18.80</td><td align="center">18.56</td></tr>
  <tr><td align="left">SSIM ↑</td><td align="center">0.665</td><td align="center">0.664</td><td align="center"><b>0.672</b></td><td align="center">0.666</td><td align="center">0.652</td><td align="center">0.637</td></tr>
  <tr><td align="left">Tumour MAE ↓</td><td align="center"><b>0.254</b></td><td align="center">0.254</td><td align="center">0.260</td><td align="center">0.269</td><td align="center">0.280</td><td align="center">0.294</td></tr>
  <tr><td align="left">Time (s, A40)</td><td align="center"><b>0.16</b></td><td align="center">0.30</td><td align="center">0.44</td><td align="center">0.73</td><td align="center">1.43</td><td align="center">2.84</td></tr>
</table>

**Uncertainty.** The voxelwise standard deviation of eight samples pointed to the 10% of brain voxels with the largest
error with a median AUROC of 0.69 per scan (validation scans; interquartile range 0.62–0.74).

<details>
<summary>BraTS: qualitative results and the effect of the number of sampling steps</summary>
<br>
<p align="center"><img src="assets/brats_qualitative.png" alt="Three BraTS test cases" width="100%"></p>

Three test cases, chosen by rule: the 25th, 50th and 75th percentile (top to bottom) of our PSNR among the scans with
enhancing tumour, at the axial slice with the largest enhancing area. Blue contour: enhancing tumour. Numbers: PSNR of
the volume.

<p align="center"><img src="assets/brats_steps.png" alt="BraTS: number of steps" width="85%"></p>

BraTS validation scans; the circle marks the five steps used for the test set.

</details>

## Baselines

<table>
  <tr><th width="110" align="left">Method</th><th width="600" align="left">Paper</th><th width="130" align="center">Code</th></tr>
  <tr><td align="left">Med&#8209;DDPM</td><td align="left">Dorjsembe et al., <a href="https://doi.org/10.1109/JBHI.2024.3385504">Conditional Diffusion Models for Semantic 3D Brain MRI Synthesis</a>, IEEE JBHI 2024</td><td align="center"><a href="https://github.com/mobaidoctor/med-ddpm">official</a></td></tr>
  <tr><td align="left">cWDM</td><td align="left">Friedrich et al., <a href="https://doi.org/10.1007/978-3-032-31709-4_45">cWDM: Conditional Wavelet Diffusion Models for Cross-Modality 3D Medical Image Synthesis</a>, BraTS 2024 (LNCS 15354)</td><td align="center"><a href="https://github.com/pfriedri/cwdm">official</a></td></tr>
  <tr><td align="left">AsynDiff</td><td align="left">Han et al., <a href="https://doi.org/10.1007/978-3-032-38189-7_3">AsynDiff: Asynchronous-Timestep Diffusion with Noise-Aware Attention for Multi-Sequence MRI Synthesis</a>, MICCAI 2026</td><td align="center">official</td></tr>
  <tr><td align="left">JiR</td><td align="left">Mei et al., Time Matters: Rethinking Diffusion and Flow Models in One-Step Medical Image Translation, MICCAI 2026</td><td align="center"><a href="https://github.com/siyuan-mei/JiR">official</a></td></tr>
  <tr><td align="left">VolDiT</td><td align="left">Seyfarth et al., <a href="https://arxiv.org/abs/2603.25181">VolDiT: Controllable Volumetric Medical Image Synthesis with Diffusion Transformers</a>, arXiv 2026</td><td align="center"><a href="https://github.com/Cardio-AI/voldit">official</a></td></tr>
</table>

Med-DDPM, cWDM and AsynDiff are compared on WMH; Med-DDPM, JiR and VolDiT on BraTS. On BraTS, the baselines were trained
for 100k steps; VolDiT was adapted by concatenating the source latent to its input and fine-tuned for another 30k steps at
the last timestep.

## Usage

### 1. Installation

```bash
git clone --recursive https://github.com/NTUmdi-IMDL/loop_med-DDPM
cd loop_med-DDPM
pip install -r requirements.txt
```

`--recursive` also fetches two unchanged upstream repositories as submodules:
[Med-DDPM](https://github.com/mobaidoctor/med-ddpm) (`med-ddpm/`, commit `2b14ee6`, whose 3D U-Net we build on) and
[cWDM](https://github.com/pfriedri/cwdm) (`third_party/cwdm/`, commit `1e4a1e5`, only for its cost measurement).
Training and inference need a CUDA GPU; we used one RTX 5070 (12 GB) with bfloat16.

### 2. Data

<table>
  <tr><th width="200" align="left">Data set</th><th width="130" align="center">Website</th><th width="110" align="center">Download</th><th width="60" align="center">Train</th><th width="50" align="center">Val</th><th width="50" align="center">Test</th><th width="170" align="center">Split (CSV)</th></tr>
  <tr><td align="left">MICCAI WMH 2017</td><td align="center"><a href="https://wmh.isi.uu.nl/">wmh.isi.uu.nl</a></td><td align="center"><a href="https://doi.org/10.34894/AECRSD">DataverseNL</a></td><td align="center">54</td><td align="center">6</td><td align="center">110</td><td align="center"><a href="prep/wmh2017.csv">wmh2017.csv</a></td></tr>
  <tr><td align="left">BraTS 2023 GLI, training release</td><td align="center"><a href="https://www.synapse.org/brats2023">synapse.org/brats2023</a></td><td align="center">Synapse (registration)</td><td align="center">1000</td><td align="center">125</td><td align="center">126</td><td align="center"><a href="brats/brats_seed42.csv">brats_seed42.csv</a></td></tr>
</table>

**WMH**

```bash
python prep/download_wmh.py data/WMH          # T1, FLAIR and lesion labels (about 1.7 GB), SHA-1 checked
python prep/wmh.py data/WMH data/data_flair    # preprocessing
```

The split is the official test set, with six official training cases (two per scanner) for validation.
Preprocessing: 1 mm in-plane (3 mm slices kept), head mask
from T1 only, T1 from its 0.5th–99.5th percentiles to [−1, 1], FLAIR divided by its 95th percentile, clipped to [0, 3]
and mapped to [−1, 1]. [`prep/iso_wmh.json`](prep/iso_wmh.json) is the isotonic T1 → FLAIR intensity mapping of the
diffusion start, fitted on the training cases.

**BraTS**

```bash
python brats/prep_brats.py <folder with the BraTS-GLI-* cases> data/brats
python brats/link_brats.py data/brats data/data_brats
```

The 1,251 scans of 1,133 patients are split by patient (seed 42), so no patient is in two sets. Preprocessing: one fixed
crop to 192 × 224 × 160 voxels at 1 mm; brain mask from the non-zero voxels of the four modalities; each modality divided
by its 99.5th percentile in the mask, clipped to [0, 1] and mapped to [−1, 1].

### 3. Training

**WMH**

```bash
python wmh.py train --place dec8 --loops 4 --step-aware --seed 42 \
    --wave --pred x0 --deep 128 --lr-end 1e-5 --patch 96,240,240 --steps 50000 --stop-at 25000 \
    --probe-every 2500 --ddim 5 --ddpm 1,5,25 --out runs/v2
```

<table>
  <tr><th width="210" align="left">Option</th><th width="560" align="left">Meaning</th></tr>
  <tr><td><code>--wave</code></td><td>The network operates on single-level orthonormal 3D Haar coefficients; the noise is added in image space, which is equivalent</td></tr>
  <tr><td><code>--deep 128</code></td><td>Compact U-Net: 64, 128, 192, 128 channels (Med-DDPM: 256 at the deepest level)</td></tr>
  <tr><td><code>--place dec8 --loops 4 --step-aware</code></td><td>Looped transformer after the first 1/8-scale decoder block, 4 loops with shared weights, loop-index embedding and learned step size</td></tr>
  <tr><td><code>--place none</code></td><td>The same model without the looped transformer</td></tr>
  <tr><td><code>--pred x0</code></td><td>The network predicts the clean image; L1 loss, plus an auxiliary L1 loss (weight 0.1) on a 1/4-resolution image predicted after each loop</td></tr>
  <tr><td><code>--patch 96,240,240</code></td><td>Maximum crop (z, x, y); every padded WMH volume is smaller, so each step uses a whole volume</td></tr>
  <tr><td><code>--steps 50000 --stop-at 25000</code></td><td>Cosine learning-rate schedule over 50k iterations (10<sup>−4</sup> → 10<sup>−5</sup>), stopped at 25k</td></tr>
</table>

Every 2.5k steps, the EMA weights (decay 0.999) are scored by the denoising L1 loss on the validation scans at
t = 25, 75, 125, 175 and 225 with fixed noise; the checkpoint with the lowest value is saved as `runs/v2/<run>/best.pt`. The paper uses seeds 42,
43 and 44. [`scripts/reproduce.sh`](scripts/reproduce.sh) (Linux) and [`scripts/reproduce.bat`](scripts/reproduce.bat)
(Windows) run everything from the download to the figures; one training run takes 1–2 h on an RTX 5070.

**BraTS**

```bash
python brats/train.py --name base_s42 --data data/data_brats --out runs/brats/ckpt --seed 42
```

Same model and loss, 200k iterations, learning rate 10<sup>−4</sup> → 10<sup>−5</sup> (cosine). Each step takes a random
crop of 96 of the 160 axial slices at full in-plane size; at test time the whole volume is processed at once. The results
use the EMA weights of the last step (`ema.pt`). A job queue for a GPU server is described in
[`brats/README.md`](brats/README.md).

### 4. Pretrained checkpoints

Six files (about 525 MB) in [`checkpoints/`](checkpoints), stored with Git LFS. `git clone` fetches them when
[Git LFS](https://git-lfs.com) is installed; to clone without them, set `GIT_LFS_SKIP_SMUDGE=1`.

```bash
python scripts/get_checkpoints.py              # puts them in runs/v2/<run>/best.pt, MD5 checked
```

The script copies the cloned files, or downloads them if they were not fetched.

<table>
  <tr><th width="160" align="left">Seed</th><th width="250" align="center">Ours (looped transformer)</th><th width="250" align="center">Without the loop</th></tr>
  <tr><td>42</td><td align="center"><a href="checkpoints/wmh_loop_s42.pt">wmh_loop_s42.pt</a>, 89 MB</td><td align="center"><a href="checkpoints/wmh_noloop_s42.pt">wmh_noloop_s42.pt</a>, 86 MB</td></tr>
  <tr><td>43</td><td align="center"><a href="checkpoints/wmh_loop_s43.pt">wmh_loop_s43.pt</a>, 89 MB</td><td align="center"><a href="checkpoints/wmh_noloop_s43.pt">wmh_noloop_s43.pt</a>, 86 MB</td></tr>
  <tr><td>44</td><td align="center"><a href="checkpoints/wmh_loop_s44.pt">wmh_loop_s44.pt</a>, 89 MB</td><td align="center"><a href="checkpoints/wmh_noloop_s44.pt">wmh_noloop_s44.pt</a>, 86 MB</td></tr>
</table>

- Each file is the `best.pt` of its run: the EMA weights (`ema`) at the lowest validation denoising loss.
- All six are WMH models. The BraTS weights are not included.

<details>
<summary>MD5 checksums</summary>

```
9144d12eb98bdd267380add38ca9cc2a  wmh_loop_s42.pt
3100033b3c008a28dddfe85519c38114  wmh_loop_s43.pt
0517eef620756dab989ac0a98366daa9  wmh_loop_s44.pt
3f9bb89ccfb7fc96166d6c649d19a81d  wmh_noloop_s42.pt
82595d7895dbb3504088a48452a0bf78  wmh_noloop_s43.pt
1fc5391f48f188dc386f6b4d63d4011c  wmh_noloop_s44.pt
```

</details>

### 5. Evaluation

**WMH**

```bash
python tools/paper_eval.py --quick --skip-meddpm-all --out runs/paper_quick   # 2 cases, checks that it runs
python tools/paper_eval.py                                                    # 2-3 h, results in runs/paper/
```

[`tools/paper_eval.py`](tools/paper_eval.py) scores the 110 test cases for the three seeds at 1, 5, 10 and 25 sampling
steps, measures parameters, FLOPs, run time and peak memory of Med-DDPM, cWDM and our model on the same GPU, and
re-runs Med-DDPM on the test set. The image metrics:

<table>
  <tr><th width="200" align="left">Metric</th><th width="570" align="left">Definition</th></tr>
  <tr><td>MAE, PSNR</td><td>Inside the head mask, FLAIR in P95 units x = (v + 1) / 2 × 3; PSNR = 10 log<sub>10</sub>(9 / MSE)</td></tr>
  <tr><td>SSIM</td><td>3D SSIM, Gaussian window σ = 1.5, data range 3, averaged over the head mask</td></tr>
  <tr><td>Lesion MAE</td><td>MAE over the annotated WMH voxels (label 1)</td></tr>
  <tr><td>Cost</td><td>Parameters, NFE, FLOPs per volume (PyTorch FLOP counter, 1 MAC = 2 FLOPs), time per volume (median network time of one evaluation over 20 runs × NFE, without data loading) and peak GPU memory. Ours and Med-DDPM at the median padded test size (48 × 176 × 224), cWDM at its own input size (224 × 224 × 160)</td></tr>
</table>

Sampling for evaluation: start from pure Gaussian noise at t = 249 (the last step of the schedule, ᾱ < 1e-7), five
steps at t = 249, 187, 124, 62 and 0 with the DDIM update at η = 1 (stochastic, like DDPM), the predicted clean image
clipped to [−1, 1] at every step, and a fixed noise seed per case (1000 + case index). The prediction at t = 0 is the
output. Med-DDPM is sampled with its own protocol: 226 steps from t = 225, starting from a noised copy of the source
mapped to FLAIR intensities ([`prep/iso_wmh.json`](prep/iso_wmh.json)).

**BraTS**

```bash
python brats/eval.py runs/brats/ckpt/base_s42/<run>/ema.pt runs/brats/eval/test.csv data/data_brats test
python brats/eval.py runs/brats/ckpt/base_s42/<run>/ema.pt runs/brats/eval/val_1.csv data/data_brats val --steps 1
```

Same sampler. MAE, PSNR (data range 1) and SSIM (Gaussian, σ = 1.5) inside the brain mask on the [0, 1] scale; `et_mae` is
the MAE over the enhancing tumour. `--save DIR` keeps the predictions, from which the animation above was made:

```bash
python brats/eval.py runs/brats/ckpt/base_s42/<run>/ema.pt runs/brats/eval/demo.csv data/data_brats test --only BraTS-GLI-00285-000 --save runs/brats/pred
python paper/make_demo_gifs.py data/data_brats runs/brats/pred BraTS-GLI-00285-000 assets/demo t1w2t1ce
```

### 6. Numbers and figures of the paper

```bash
python tools/paper_eval.py                 # Med-DDPM re-run, cost benchmark
python tools/ablation_sampling.py          # validation sweep of the start step
python tools/eval_noise_start.py           # test set with the final sampler (ours, no-loop ablation); validation steps
python paper/merge_scores.py runs/paper     # final score table: ours from test_scores_noise.csv, Med-DDPM from test_scores.csv
python paper/make_numbers.py runs/paper/test_scores_final.csv runs/paper/bench.csv paper/numbers.tex
python paper/fig2_qualitative.py data/data_flair runs/paper/pred_ours_noise_s42 runs/paper/pred_meddpm runs/paper/test_scores_final.csv paper/fig2_qualitative.pdf <pred_cwdm_dir> <pred_asyndiff_dir>
python paper/fig3_cost_steps.py runs/paper/test_scores_final.csv runs/paper/bench.csv paper/fig3_cost_steps.pdf
```

The image metrics of cWDM and AsynDiff, and of Med-DDPM in Table I, are the values of the shared WMH evaluation table
(same split and evaluation code); they are written in `paper/make_numbers.py`.

## Files

<table>
  <tr><th width="230" align="left">Path</th><th width="540" align="left">Content</th></tr>
  <tr><td><code>wmh.py</code></td><td>Training, validation sampling and scoring on WMH 2017</td></tr>
  <tr><td><code>loopddpm/loop_net.py</code></td><td>Wavelet U-Net with the step-aware looped transformer</td></tr>
  <tr><td><code>loopddpm/looped_unet.py</code></td><td>Transformer block and 3D sinusoidal position code</td></tr>
  <tr><td><code>prep/</code></td><td>Download, preprocessing, split and intensity mapping</td></tr>
  <tr><td><code>brats/</code></td><td>T1W → T1CE on BraTS: preprocessing, split, training, evaluation and job queue (<a href="brats/README.md">README</a>)</td></tr>
  <tr><td><code>tools/paper_eval.py</code></td><td>Metrics, Med-DDPM re-run and cost measurement</td></tr>
  <tr><td><code>tools/eval_noise_start.py</code></td><td>Test-set evaluation with the final sampler (pure-noise start)</td></tr>
  <tr><td><code>tools/ablation_sampling.py</code>, <code>tools/eval_runs.py</code></td><td>Validation sweep of the start step; evaluation of ablation runs</td></tr>
  <tr><td><code>tools/downstream/</code></td><td>Downstream WMH segmentation with nnU-Net and the official challenge metrics</td></tr>
  <tr><td><code>paper/</code></td><td>Numbers and figures of the paper</td></tr>
  <tr><td><code>checkpoints/</code></td><td>Trained weights (Git LFS)</td></tr>
  <tr><td><code>scripts/</code></td><td>Checkpoint set-up and the full pipeline</td></tr>
</table>

## Citation

The paper is submitted to IEEE EMBC 2027.

```bibtex
@inproceedings{chang2027loopwavelet,
  title     = {Few-Step Wavelet Diffusion with a Looped Transformer for Lightweight 3D {MRI} Translation},
  author    = {Chang, Chia-Hsuan and Hung, Shao-Yang and Dorjsembe, Zolnamar and Xiao, Furen},
  booktitle = {Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)},
  year      = {2027},
  note      = {Submitted}
}
```

If you use the BraTS data, please also cite its sources:

- U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification",
  [arXiv:2107.02314](https://arxiv.org/abs/2107.02314), 2021.
- B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)", *IEEE TMI* 34(10), 2015,
  [doi:10.1109/TMI.2014.2377694](https://doi.org/10.1109/TMI.2014.2377694).
- S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic
  features", *Scientific Data* 4:170117, 2017, [doi:10.1038/sdata.2017.117](https://doi.org/10.1038/sdata.2017.117).

## Licence and acknowledgements

GPL-3.0, as Med-DDPM, on which the model is built. The sample images of the WMH Segmentation Challenge are
shown under its CC BY-NC 4.0 licence (Kuijf et al., *IEEE TMI* 2019). The sample images of
BraTS come from the BraTS 2023 GLI training release (sources above). This work was supported in part by the National
Science and Technology Council of Taiwan (114-2314-B-002-135-MY3).
