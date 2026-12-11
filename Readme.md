# IGELNet: Illumination-Guided Mamba with Edge-Guided Lighten Cross-Attention for Low-Light Image Enhancement

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![SSM Engine](https://img.shields.io/badge/IG__Mamba-CUDA%20%2B%20Pure%20PyTorch-brightgreen.svg)](net/IG_Mamba.py)

**IGELNet** ([`net/igelnet.py`](net/igelnet.py)) is an end-to-end framework for **Low-Light Image Enhancement (LLIE)** that decouples brightness restoration from color recovery in HVI space, combining **Illumination-Guided Mamba (`IG_Mamba`)** with **Edge-Guided Lighten Cross-Attention (`Edge_Guided_I_LCA`)**.

<p align="center">
  <a href="#1-architecture">Architecture</a> •
  <a href="#2-pretrained-models--benchmarks">Pretrained Models</a> •
  <a href="#3-installation">Installation</a> •
  <a href="#4-dataset-preparation">Datasets</a> •
  <a href="#5-evaluation-with-pretrained-weights">Evaluation</a> •
  <a href="#6-training">Training</a> •
  <a href="#7-edge-deployment--utilities">Edge & Utilities</a>
</p>

---

## 1. Architecture

<p align="center">
  <img src="pic/Main%20Pipeline.jpg" alt="IGELNet Main Pipeline and Edge Extractor" width="95%"/>
</p>
<p align="center"><em>Overall IGELNet pipeline (a) and multi-directional Structural Edge Extractor (b).</em></p>

- **HVI Color-Intensity Decoupling ([`net/HVI_transform.py`](net/HVI_transform.py)):** Maps sRGB images into polarized Horizontal/Vertical chrominance (`HV`) and Intensity (`I`), separating illumination adjustment from color recovery.
- **Structural Edge Extractor ([`net/edge_filter.py`](net/edge_filter.py)):** Applies Gaussian pre-filtering to suppress dark noise, followed by Sobel-X, Sobel-Y, and Laplacian filters fused via a learnable $1\times 1$ convolution + Sigmoid priority map.
- **Edge-Guided Lighten Cross-Attention ([`net/Edge_LCA.py`](net/Edge_LCA.py)):** Modulates $Q/K$ attention across scales using the structural edge map and applies spatial edge gating to sharpen details while suppressing noise in flat dark areas.
- **Illumination-Guided Mamba ([`net/IG_Mamba.py`](net/IG_Mamba.py)):** Uses refined `I` features to modulate selective-scan parameters ($\Delta_m$, $C_m$) over 4-directional 2D scans in linear $\mathcal{O}(N)$ complexity, with automatic fallback from `mamba_ssm` CUDA kernels to Pure PyTorch (works out of the box on Windows and edge devices).

<p align="center">
  <img src="pic/Edge%20LCA.jpg" alt="Edge-Guided Lighten Cross-Attention" width="49%"/>
  <img src="pic/IG%20Mamba.jpg" alt="Illumination-Guided Mamba Block" width="49%"/>
</p>
<p align="center"><em>Left: Edge-Guided Lighten Cross-Attention (<code>Edge_Guided_I_LCA</code>). Right: Illumination-Guided Mamba (<code>IG_Mamba</code>).</em></p>

<details>
<summary><b>Why HVI Color Space?</b> (Click to expand)</summary>

<p align="center">
  <img src="pic/hvi.png" alt="HVI Color Space Motivation" width="85%"/>
</p>
<p align="center"><em>HVI polarization and learnable intensity mapping eliminate HSV red-discontinuity and black-plane artifacts.</em></p>

</details>

---

## 2. Pretrained Models & Benchmarks

All pretrained weights are included directly under [`pretrained_models/`](pretrained_models).

| Dataset | Checkpoint | Epoch | PSNR ↑ | SSIM ↑ | LPIPS ↓ | GT-Mean (PSNR / SSIM / LPIPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **LOLv1** | [`pretrained_models/LOLv1/best_PSNR.pth`](pretrained_models/LOLv1/best_PSNR.pth) | 595 | **24.78 dB** | 0.8636 | 0.0849 | 28.00 / 0.8795 / 0.0800 |
| **LOLv1** | [`pretrained_models/LOLv1/best_SSIM.pth`](pretrained_models/LOLv1/best_SSIM.pth) | 775 | 23.98 dB | **0.8641** | 0.0841 | 27.75 / 0.8808 / 0.0790 |
| **LOLv1** | [`pretrained_models/LOLv1/best_LPIPS.pth`](pretrained_models/LOLv1/best_LPIPS.pth) | 945 | 23.49 dB | 0.8623 | **0.0804** | 27.90 / 0.8812 / 0.0739 |
| **LOLv2-Real** | [`pretrained_models/LOLv2_Real/best_PSNR.pth`](pretrained_models/LOLv2_Real/best_PSNR.pth) | 255 | **24.33 dB** | 0.8639 | 0.1368 | 27.86 / 0.8812 / 0.1316 |
| **LOLv2-Real** | [`pretrained_models/LOLv2_Real/best_SSIM.pth`](pretrained_models/LOLv2_Real/best_SSIM.pth) | 870 | 23.85 dB | **0.8687** | 0.1264 | 28.00 / 0.8860 / 0.1211 |
| **LOLv2-Real** | [`pretrained_models/LOLv2_Real/best_LPIPS.pth`](pretrained_models/LOLv2_Real/best_LPIPS.pth) | 330 | 23.92 dB | 0.8644 | **0.1263** | 27.79 / 0.8835 / 0.1208 |
| **LOLv2-Syn** | [`pretrained_models/LOLv2_Syn/best_PSNR.pth`](pretrained_models/LOLv2_Syn/best_PSNR.pth) | 455 | **26.10 dB** | 0.9421 | 0.0418 | 30.12 / 0.9511 / 0.0378 |
| **LOLv2-Syn** | [`pretrained_models/LOLv2_Syn/best_SSIM_LPIPS.pth`](pretrained_models/LOLv2_Syn/best_SSIM_LPIPS.pth) | 445 | 25.85 dB | **0.9422** | **0.0407** | 29.83 / 0.9507 / 0.0372 |
| **Unpaired** | [`pretrained_models/Unpaired/best_NIQE.pth`](pretrained_models/Unpaired/best_NIQE.pth) | — | — | — | — | Best NIQE for DICM, LIME, MEF, NPE, VV & Edge |

<details>
<summary><b>Validation Learning Curves (LOLv1, LOLv2-Real, LOLv2-Synthetic)</b></summary>

| LOLv1 (1000 Epochs) | LOLv2-Real (1000 Epochs) | LOLv2-Synthetic (500 Epochs) |
| :---: | :---: | :---: |
| <img src="pic/learning_curve_lol_v1.jpg" alt="LOLv1 Learning Curve" width="100%"/> | <img src="pic/learning_curve_lol_v2_real.jpg" alt="LOLv2-Real Learning Curve" width="100%"/> | <img src="pic/learning_curve_lol_v2_syn.jpg" alt="LOLv2-Synthetic Learning Curve" width="100%"/> |

</details>

---

## 3. Installation

**1. Create Conda environment (Python 3.10):**
```bash
git clone https://github.com/Vinhnub/IGELNet-IGMamba-EdgeLCA.git
cd IGELNet-IGMamba-EdgeLCA

conda create -n igelnet python=3.10 -y
conda activate igelnet
```

**2. Install PyTorch (CUDA 12.8):**
```bash
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128
```

**3. Install Mamba via prebuilt `.whl`:**

Download the prebuilt `mamba_ssm` `.whl` file matching **Python 3.10**, **PyTorch 2.9.0**, and **CUDA 12.8** from the official [Mamba releases](https://github.com/state-spaces/mamba/releases) and install it:
```bash
pip install <mamba_ssm_cp310_torch2.9_cu128>.whl
```
*(Note: On Windows or environments without `mamba_ssm`, [`net/IG_Mamba.py`](net/IG_Mamba.py) automatically falls back to its vectorized Pure-PyTorch implementation.)*

**4. Install remaining dependencies from `requirements.txt`:**
```bash
pip install -r requirements.txt
```

> [!NOTE]
> If [`requirements.txt`](requirements.txt) still pins older `torch`/`torchvision` versions (`torch==1.13.1`), comment out or remove those lines first to avoid downgrading PyTorch 2.9.0.

---

## 4. Dataset Preparation

<p align="center">
  <img src="pic/dataset_samples_paired.jpg" alt="Paired Benchmarks" width="95%"/>
</p>
<p align="center">
  <img src="pic/dataset_samples_unpaired.jpg" alt="Unpaired Benchmarks" width="95%"/>
</p>

Place paired and unpaired datasets under `dataset/` using the layout expected by [`eval.py`](eval.py) and [`measure.py`](measure.py):

```text
dataset/
├── LOL/
│   ├── LOLv1/
│   │   ├── train/{low, high}
│   │   └── test/{low, high}             # 15 test pairs
│   ├── LOLv2-real/
│   │   ├── Train/{Input, GT}
│   │   └── Test/{Input, GT}             # 100 test pairs
│   └── LOLv2-synthetic/
│       ├── Train/{Input, GT}
│       └── Test/{Input, GT}             # 100 test pairs
└── UnPair/
    ├── DICM/                            # 69 images
    ├── LIME/                            # 10 images
    ├── MEF/                             # 17 images
    ├── NPE/                             # 8 images
    └── VV/
```

---

## 5. Evaluation with Pretrained Weights

### 5.1. Quick Single-Image Inference ([`infer_single.py`](infer_single.py))

Enhance any dark image right away using bundled pretrained weights (supports arbitrary image sizes via automatic padding, plus `--cpu` mode):

```bash
# Using a dataset preset (auto-loads the corresponding pretrained weight)
python infer_single.py -i path/to/dark.png --lol
python infer_single.py -i path/to/dark.png --lol_v2_real
python infer_single.py -i path/to/dark.png --lol_v2_syn
python infer_single.py -i path/to/dark.png --unpaired

# Specify an exact checkpoint, custom output path, or CPU mode
python infer_single.py -i path/to/dark.png -o ./output/result.png \
  -w ./pretrained_models/LOLv1/best_LPIPS.pth --lol --cpu
```

### 5.2. Paired Benchmark Evaluation ([`eval.py`](eval.py) → [`measure.py`](measure.py))

**Step 1 — Generate enhanced images:**

```bash
# LOLv1 (best_PSNR by default; add --best_SSIM or --best_LPIPS to switch)
python eval.py --lol
python eval.py --lol --best_SSIM
python eval.py --lol --best_LPIPS

# LOLv2-Real (auto-sets alpha=0.8 for best_PSNR/best_LPIPS, 0.82 for best_SSIM, 0.84 for best_GT_mean)
python eval.py --lol_v2_real --best_PSNR
python eval.py --lol_v2_real --best_SSIM
python eval.py --lol_v2_real --best_LPIPS

# LOLv2-Synthetic (use --best_PSNR or --best_SSIM)
python eval.py --lol_v2_syn --best_PSNR
python eval.py --lol_v2_syn --best_SSIM
```

To evaluate from a custom dataset directory or weight file without editing code:
```bash
python eval.py --lol --input_dir /path/to/test/low --output_dir ./output/custom_lol/ --weight ./pretrained_models/LOLv1/best_PSNR.pth
```

**Step 2 — Compute PSNR, SSIM, and LPIPS:**

```bash
python measure.py --lol
python measure.py --lol_v2_real
python measure.py --lol_v2_syn

# Add --use_GT_mean for GT-Mean luminance-rectified evaluation
python measure.py --lol --use_GT_mean

# Or specify custom output & ground-truth folders
python measure.py --im_dir "./output/custom_lol/*.png" --label_dir /path/to/test/high/
```

### 5.3. Unpaired Real-World Evaluation ([`eval.py`](eval.py) → [`measure_niqe_bris.py`](measure_niqe_bris.py))

**Step 1 — Run inference** (defaults to `pretrained_models/Unpaired/best_NIQE.pth`):

```bash
python eval.py --unpaired --DICM
python eval.py --unpaired --LIME
python eval.py --unpaired --MEF
python eval.py --unpaired --NPE
python eval.py --unpaired --VV

# Or on any custom folder of low-light photos
python eval.py --unpaired --custome --custome_path ./path/to/photos
```

**Step 2 — Compute No-Reference NIQE & BRISQUE:**

```bash
python measure_niqe_bris.py --DICM
python measure_niqe_bris.py --LIME
python measure_niqe_bris.py --MEF
python measure_niqe_bris.py --NPE
python measure_niqe_bris.py --VV

# Or on a custom output directory
python measure_niqe_bris.py --im_dir ./output/custome
```

<details>
<summary><b>CLI Options Reference (<code>eval.py</code> &amp; <code>infer_single.py</code>)</b></summary>

| Flag | Applies to | Description |
| :--- | :--- | :--- |
| `--lol` / `--lol_v2_real` / `--lol_v2_syn` | Both | Select dataset preset (`gated` / `gated2` + default weight) |
| `--best_PSNR` / `--best_SSIM` / `--best_LPIPS` | `eval.py` | Pick which pretrained checkpoint variant to load |
| `--best_GT_mean` | `eval.py` | Use `best_PSNR.pth` with `alpha=0.84` on LOLv2-Real |
| `--unpaired` | Both | Enable unpaired real-world mode (`best_NIQE.pth`) |
| `--weight` / `-w` | Both | Override checkpoint `.pth` path |
| `--input_dir` / `--output_dir` | `eval.py` | Override input folder and output folder |
| `--alpha` / `--gamma` | Both | Custom brightness amplification `alpha` and input `gamma` |
| `--cpu` | Both | Force CPU inference when CUDA is unavailable |

</details>

---

## 6. Training

Both [`train.py`](train.py) and [`train_ddp.py`](train_ddp.py) train `CIDNet` from [`net/igelnet.py`](net/igelnet.py). Update dataset paths in [`data/options.py`](data/options.py) or pass `--data_train_*`, `--data_val_*`, and `--data_valgt_*` via CLI:

```bash
# Single-GPU training (LOLv1)
python train.py --dataset lol_v1 --cropSize 256 --batchSize 4 --lr 1e-4 --nEpochs 1000 --snapshots 5 \
  --data_train_lol_v1 ./dataset/LOL/LOLv1/train \
  --data_val_lol_v1 ./dataset/LOL/LOLv1/test/low \
  --data_valgt_lol_v1 ./dataset/LOL/LOLv1/test/high/

# Multi-GPU DDP training (e.g., 2 GPUs on LOLv2-Real)
python -m torch.distributed.run --nproc_per_node=2 train_ddp.py \
  --dataset lolv2_real --cropSize 400 --batchSize 4 --lr 1e-4 --nEpochs 1000 --dark_focus True \
  --data_train_lolv2_real ./dataset/LOL/LOLv2-real/Train \
  --data_val_lolv2_real ./dataset/LOL/LOLv2-real/Test/Input \
  --data_valgt_lolv2_real ./dataset/LOL/LOLv2-real/Test/GT/
```

<details>
<summary><b>Key Training Arguments (<code>data/options.py</code>)</b></summary>

| Argument | Default | Description |
| :--- | :---: | :--- |
| `--dataset` | `lol_v1` | `lol_v1`, `lolv2_real`, `lolv2_syn`, `lol_blur`, `SID`, `SICE_mix`, `SICE_grad`, `fivek`, `small` |
| `--cropSize` / `--batchSize` | `384` / `1` | Random training patch size and per-GPU batch size |
| `--nEpochs` / `--lr` | `1000` / `1e-4` | Total epochs and initial learning rate (Cosine Annealing Restart) |
| `--dark_focus` | `True` | Prioritizes severely dark regions in `IG_Mamba` and `LSGD` loss |
| `--L1_weight` / `--D_weight` | `1.0` / `0.5` | Weights for L1 and SSIM losses |
| `--E_weight` / `--P_weight` / `--LSGD_weight` | `50.0` / `0.01` / `1.0` | Weights for Edge, VGG Perceptual, and Region LSGD losses |
| `--start_epoch` | `0` | Resume training from checkpoint at epoch `start_epoch` |

</details>

---

## 7. Edge Deployment & Utilities

<p align="center">
  <img src="pic/application.png" alt="EdgeLLIE Demo on NVIDIA Jetson Orin Nano" width="90%"/>
</p>
<p align="center"><em>Real-time EdgeLLIE deployment on NVIDIA Jetson Orin Nano (15W) running <code>pretrained_models/Unpaired/best_NIQE.pth</code>.</em></p>

- **Complexity Profiling ([`net_test.py`](net_test.py)):** Measures parameter count, FLOPs (`256x256`), and GPU inference latency.
- **HVI Space Visualization ([`convert_hvi.py`](convert_hvi.py)):** Converts RGB images into `HV` chrominance and `I` intensity maps.
- **SID / LOL-Blur Scripts ([`eval_SID_blur.py`](eval_SID_blur.py), [`measure_SID_blur.py`](measure_SID_blur.py)):** Dedicated evaluation scripts for multi-folder Sony-Total-Dark (SID) and LOL-Blur benchmarks.

---

## 8. Project Structure

```text
IGELNet-IGMamba-EdgeLCA/
├── data/                       # Dataset loaders, CLI options, and LR schedulers
├── loss/                       # L1, SSIM, VGG Perceptual, Edge, Dark-Focused LSGD, NIQE utils
├── net/
│   ├── igelnet.py              # [Main] IGELNet (HVI + EdgeExtractor + Edge_LCA + IG_Mamba)
│   ├── Edge_LCA.py             # Edge-Guided Lighten Cross-Attention
│   ├── IG_Mamba.py             # Illumination-Guided Mamba (CUDA & Pure-PyTorch dual engine)
│   ├── edge_filter.py          # Gaussian + Sobel + Laplacian EdgeExtractor
│   ├── HVI_transform.py        # RGB <-> HVI color space transformation
│   └── CIDNet_base.py          # Baseline CIDNet architecture
├── pic/                        # Pipeline diagrams, learning curves, and demo screenshots
├── pretrained_models/          # Pretrained checkpoints & training logs (LOLv1, LOLv2, Unpaired)
├── infer_single.py             # Single-image inference CLI (GPU/CPU)
├── eval.py                     # Batch dataset inference CLI
├── measure.py                  # Full-reference metrics (PSNR, SSIM, LPIPS)
├── measure_niqe_bris.py        # No-reference metrics (NIQE, BRISQUE)
├── train.py / train_ddp.py     # Single-GPU and Multi-GPU DDP training scripts
└── requirements.txt            # Python package dependencies
```

---

## Citation

If you find this work helpful in your research, please consider citing:

```bibtex
@article{igelnet_2026,
  title={IGELNet: Illumination-Guided Mamba with Edge-Guided Lighten Cross-Attention for Low-Light Image Enhancement},
  author={Vinh Nub and Collaborators},
  year={2026}
}
```

**Acknowledgements:** Built upon ideas from [HVI-CIDNet](https://github.com/Fediory/HVI-CIDNet), [Mamba](https://github.com/state-spaces/mamba), and LREMNet.
