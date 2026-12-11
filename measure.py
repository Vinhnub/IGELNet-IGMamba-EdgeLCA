import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "0"
import torch
import glob
import cv2
import lpips
import numpy as np
from PIL import Image
from tqdm import tqdm
import argparse


_IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}


def _collect_image_paths(im_dir):
    if os.path.isdir(im_dir):
        paths = [
            os.path.join(im_dir, f)
            for f in sorted(os.listdir(im_dir))
            if os.path.splitext(f)[1].lower() in _IMAGE_EXTS
        ]
    else:
        paths = sorted(glob.glob(im_dir))
    return paths


def ssim(prediction, target):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2
    img1 = prediction.astype(np.float64)
    img2 = target.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())
    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


def calculate_ssim(target, ref):
    '''
    calculate SSIM
    the same outputs as MATLAB's
    img1, img2: [0, 255]
    '''
    img1 = np.array(target, dtype=np.float64)
    img2 = np.array(ref, dtype=np.float64)
    if not img1.shape == img2.shape:
        raise ValueError('Input images must have the same dimensions.')
    if img1.ndim == 2:
        return ssim(img1, img2)
    elif img1.ndim == 3:
        if img1.shape[2] == 3:
            ssims = []
            for i in range(3):
                ssims.append(ssim(img1[:, :, i], img2[:, :, i]))
            return np.array(ssims).mean()
        elif img1.shape[2] == 1:
            return ssim(np.squeeze(img1), np.squeeze(img2))
    else:
        raise ValueError('Wrong input image dimensions.')


def calculate_psnr(target, ref):
    img1 = np.array(target, dtype=np.float32)
    img2 = np.array(ref, dtype=np.float32)
    diff = img1 - img2
    psnr = 10.0 * np.log10(255.0 * 255.0 / (np.mean(np.square(diff)) + 1e-8))
    return psnr


def metrics(im_dir, label_dir, use_GT_mean):
    im_paths = _collect_image_paths(im_dir)
    if len(im_paths) == 0:
        raise FileNotFoundError(f"No images found matching: {im_dir}")

    avg_psnr = 0
    avg_ssim = 0
    avg_lpips = 0
    n = 0
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loss_fn = lpips.LPIPS(net='alex').to(device)
    for item in tqdm(im_paths):
        n += 1

        im1 = Image.open(item).convert('RGB')
        name = os.path.basename(item)
        gt_path = os.path.join(label_dir, name)
        if not os.path.isfile(gt_path):
            raise FileNotFoundError(f"Ground-truth image not found: {gt_path}")

        im2 = Image.open(gt_path).convert('RGB')
        (h, w) = im2.size
        im1 = im1.resize((h, w))
        im1 = np.array(im1)
        im2 = np.array(im2)

        if use_GT_mean:
            mean_restored = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY).mean()
            mean_target = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY).mean()
            if mean_restored > 0:
                im1 = np.clip(im1 * (mean_target / mean_restored), 0, 255)

        score_psnr = calculate_psnr(im1, im2)
        score_ssim = calculate_ssim(im1, im2)
        ex_p0 = lpips.im2tensor(im1).to(device)
        ex_ref = lpips.im2tensor(im2).to(device)

        with torch.no_grad():
            score_lpips = loss_fn.forward(ex_ref, ex_p0)

        avg_psnr += score_psnr
        avg_ssim += score_ssim
        avg_lpips += score_lpips.item()
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    avg_psnr = avg_psnr / n
    avg_ssim = avg_ssim / n
    avg_lpips = avg_lpips / n
    return avg_psnr, avg_ssim, avg_lpips


if __name__ == '__main__':

    mea_parser = argparse.ArgumentParser(description='Measure')
    mea_parser.add_argument('--use_GT_mean', action='store_true', help='Use the mean of GT to rectify the output of the model')
    mea_parser.add_argument('--lol', action='store_true', help='measure lolv1 dataset')
    mea_parser.add_argument('--lol_v2_real', action='store_true', help='measure lol_v2_real dataset')
    mea_parser.add_argument('--lol_v2_syn', action='store_true', help='measure lol_v2_syn dataset')
    mea_parser.add_argument('--SICE_grad', action='store_true', help='measure SICE_grad dataset')
    mea_parser.add_argument('--SICE_mix', action='store_true', help='measure SICE_mix dataset')
    mea_parser.add_argument('--fivek', action='store_true', help='measure fivek dataset')
    mea_parser.add_argument('--small', action='store_true', help='measure SMALL dataset')
    mea_parser.add_argument('--im_dir', type=str, default=None, help='path or glob pattern of enhanced output images')
    mea_parser.add_argument('--label_dir', type=str, default=None, help='path to ground-truth folder')
    mea = mea_parser.parse_args()

    im_dir = None
    label_dir = None

    if mea.lol:
        im_dir = './output/LOLv1/*.png'
        label_dir = './dataset/LOL/LOLv1/test/high/'
    elif mea.lol_v2_real:
        im_dir = './output/LOLv2_real/*.png'
        label_dir = './dataset/LOL/LOLv2-real/Test/GT/'
    elif mea.lol_v2_syn:
        im_dir = './output/LOLv2_syn/*.png'
        label_dir = './dataset/LOL/LOLv2-synthetic/Test/GT/'
    elif mea.SICE_grad:
        im_dir = './output/SICE_grad/*.png'
        label_dir = './dataset/SICE/SICE_Reshape/'
    elif mea.SICE_mix:
        im_dir = './output/SICE_mix/*.png'
        label_dir = './dataset/SICE/SICE_Reshape/'
    elif mea.fivek:
        im_dir = './output/fivek/*.jpg'
        label_dir = './dataset/FiveK/test/target/'
    elif mea.small:
        im_dir = './output/SMALL/*.png'
        label_dir = './dataset/SMALL/val/high/'

    if mea.im_dir:
        im_dir = mea.im_dir
    if mea.label_dir:
        label_dir = mea.label_dir

    if not im_dir or not label_dir:
        mea_parser.error("Please specify a dataset flag (e.g., --lol, --lol_v2_real, --lol_v2_syn) or both --im_dir and --label_dir.")

    avg_psnr, avg_ssim, avg_lpips = metrics(im_dir, label_dir, mea.use_GT_mean)
    print("===> Avg.PSNR: {:.4f} dB ".format(avg_psnr))
    print("===> Avg.SSIM: {:.4f} ".format(avg_ssim))
    print("===> Avg.LPIPS: {:.4f} ".format(avg_lpips))
