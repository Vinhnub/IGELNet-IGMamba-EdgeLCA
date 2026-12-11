import os
import glob
import torch
from tqdm import tqdm
from PIL import Image
import imquality.brisque as brisque
from loss.niqe_utils import *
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
        paths = [
            p for p in sorted(glob.glob(im_dir))
            if os.path.splitext(p)[1].lower() in _IMAGE_EXTS
        ]
    return paths


# --- VÁ LỖI SKIMAGE VÀ LIBSVM CHO IMQUALITY ---
import skimage.color
_orig_rgb2gray = skimage.color.rgb2gray
def _safe_rgb2gray(rgb, *args, **kwargs):
    if hasattr(rgb, 'ndim') and rgb.ndim == 2:
        return rgb
    return _orig_rgb2gray(rgb, *args, **kwargs)
skimage.color.rgb2gray = _safe_rgb2gray
try:
    import libsvm.svmutil as svmutil
    import libsvm.svm as svm
    svmutil.PRECOMPUTED = getattr(svm, 'PRECOMPUTED', 4)
except Exception:
    pass
# -----------------------------------------------


def metrics(im_dir):
    im_paths = _collect_image_paths(im_dir)
    if len(im_paths) == 0:
        raise FileNotFoundError(f"No images found matching: {im_dir}")

    avg_niqe = 0
    n = 0
    avg_brisque = 0

    for item in tqdm(im_paths):
        n += 1

        im1 = Image.open(item).convert('RGB')
        score_brisque = brisque.score(im1)
        im1 = np.array(im1)
        score_niqe = calculate_niqe(im1)

        avg_brisque += score_brisque
        avg_niqe += score_niqe

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    avg_brisque = avg_brisque / n
    avg_niqe = avg_niqe / n
    return avg_niqe, avg_brisque


if __name__ == '__main__':

    eval_parser = argparse.ArgumentParser(description='No-Reference Evaluation (NIQE / BRISQUE)')
    eval_parser.add_argument('--DICM', action='store_true', help='evaluate DICM dataset')
    eval_parser.add_argument('--LIME', action='store_true', help='evaluate LIME dataset')
    eval_parser.add_argument('--MEF', action='store_true', help='evaluate MEF dataset')
    eval_parser.add_argument('--NPE', action='store_true', help='evaluate NPE dataset')
    eval_parser.add_argument('--VV', action='store_true', help='evaluate VV dataset')
    eval_parser.add_argument('--im_dir', type=str, default=None, help='custom output image directory or glob pattern')
    ep = eval_parser.parse_args()

    im_dir = None
    if ep.DICM:
        im_dir = './output/DICM'
    elif ep.LIME:
        im_dir = './output/LIME'
    elif ep.MEF:
        im_dir = './output/MEF'
    elif ep.NPE:
        im_dir = './output/NPE'
    elif ep.VV:
        im_dir = './output/VV'

    if ep.im_dir:
        im_dir = ep.im_dir

    if not im_dir:
        eval_parser.error("Please specify a dataset flag (--DICM, --LIME, --MEF, --NPE, --VV) or --im_dir.")

    avg_niqe, avg_brisque = metrics(im_dir)
    print("===> Avg.NIQE: {:.4f}".format(avg_niqe))
    print("===> Avg.BRISQUE: {:.4f}".format(avg_brisque))
