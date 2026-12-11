import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import argparse
from tqdm import tqdm
from data.data import *
from torchvision import transforms
from torch.utils.data import DataLoader
from loss.losses import *
from net.igelnet import CIDNet


def eval(model, testing_data_loader, model_path, output_folder, norm_size=True, LOL=False, v2=False, unpaired=False, alpha=1.0, gamma=1.0):
    torch.set_grad_enabled(False)
    state = torch.load(model_path, map_location=lambda storage, loc: storage)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    elif isinstance(state, dict) and 'model' in state:
        state = state['model']
    new_state = {}
    for k, v in state.items():
        name = k[7:] if k.startswith('module.') else k
        new_state[name] = v
    model.load_state_dict(new_state, strict=False)
    print(f'Pre-trained model is loaded from: {model_path}')
    model.eval()
    device = next(model.parameters()).device
    os.makedirs(output_folder, exist_ok=True)
    print('Evaluation:')
    if LOL:
        model.trans.gated = True
    elif v2:
        model.trans.gated2 = True
        model.trans.alpha = alpha if alpha is not None else 1.0
    elif unpaired:
        model.trans.gated2 = True
        model.trans.alpha = alpha if alpha is not None else 1.0
    for batch in tqdm(testing_data_loader):
        with torch.no_grad():
            if norm_size:
                input, name = batch[0], batch[1]
            else:
                input, name, h, w = batch[0], batch[1], batch[2], batch[3]

            input = input.to(device)
            output = model(input ** gamma)

        output = torch.clamp(output, 0, 1)
        if not norm_size:
            output = output[:, :, :h, :w]

        output_img = transforms.ToPILImage()(output.squeeze(0).cpu())
        output_img.save(os.path.join(output_folder, name[0]))
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    print('===> End evaluation')
    if LOL:
        model.trans.gated = False
    elif v2 or unpaired:
        model.trans.gated2 = False
    torch.set_grad_enabled(True)


if __name__ == '__main__':

    eval_parser = argparse.ArgumentParser(description='Eval')
    eval_parser.add_argument('--perc', action='store_true', help='trained with perceptual loss')
    eval_parser.add_argument('--lol', action='store_true', help='evaluate on LOLv1 dataset')
    eval_parser.add_argument('--lol_v2_real', action='store_true', help='evaluate on LOLv2-Real dataset')
    eval_parser.add_argument('--lol_v2_syn', action='store_true', help='evaluate on LOLv2-Synthetic dataset')
    eval_parser.add_argument('--SICE_grad', action='store_true', help='evaluate on SICE_grad dataset')
    eval_parser.add_argument('--SICE_mix', action='store_true', help='evaluate on SICE_mix dataset')
    eval_parser.add_argument('--fivek', action='store_true', help='evaluate on FiveK dataset')
    eval_parser.add_argument('--small', action='store_true', help='evaluate on SMALL dataset')

    eval_parser.add_argument('--best_GT_mean', action='store_true', help='use best GT-mean alpha setting for LOLv2-Real')
    eval_parser.add_argument('--best_PSNR', action='store_true', help='use best_PSNR pretrained checkpoint')
    eval_parser.add_argument('--best_SSIM', action='store_true', help='use best_SSIM pretrained checkpoint')
    eval_parser.add_argument('--best_LPIPS', action='store_true', help='use best_LPIPS pretrained checkpoint')

    eval_parser.add_argument('--custome', action='store_true', help='evaluate on a custom unpaired folder')
    eval_parser.add_argument('--custome_path', type=str, default='./YOLO', help='path to custom folder (with --unpaired --custome)')
    eval_parser.add_argument('--unpaired', action='store_true', help='evaluate on unpaired dataset')
    eval_parser.add_argument('--DICM', action='store_true', help='evaluate on DICM dataset')
    eval_parser.add_argument('--LIME', action='store_true', help='evaluate on LIME dataset')
    eval_parser.add_argument('--MEF', action='store_true', help='evaluate on MEF dataset')
    eval_parser.add_argument('--NPE', action='store_true', help='evaluate on NPE dataset')
    eval_parser.add_argument('--VV', action='store_true', help='evaluate on VV dataset')
    eval_parser.add_argument('--alpha', type=float, default=None, help='illumination amplification factor alpha')
    eval_parser.add_argument('--gamma', type=float, default=1.0, help='input gamma correction')
    eval_parser.add_argument('--unpaired_weights', type=str, default='./pretrained_models/Unpaired/best_NIQE.pth', help='default weight path for unpaired evaluation')
    eval_parser.add_argument('--weight', type=str, default=None, help='custom path to .pth checkpoint, overrides preset weight')
    eval_parser.add_argument('--input_dir', type=str, default=None, help='custom input image folder, overrides preset dataset path')
    eval_parser.add_argument('--output_dir', type=str, default=None, help='custom output folder, overrides preset output path')
    eval_parser.add_argument('--cpu', action='store_true', help='run evaluation on CPU')

    ep = eval_parser.parse_args()

    device = torch.device('cpu' if (ep.cpu or not torch.cuda.is_available()) else 'cuda')
    if not ep.cpu and not torch.cuda.is_available():
        print('Warning: CUDA is not available, falling back to CPU.')

    os.makedirs('./output', exist_ok=True)

    norm_size = True
    num_workers = 1
    alpha = None
    input_dir = None
    output_folder = None
    weight_path = None
    use_small_loader = False
    unpaired_mode = ep.unpaired

    if ep.lol:
        input_dir = './dataset/LOL/LOLv1/test/low'
        output_folder = './output/LOLv1/'
        if ep.best_SSIM:
            weight_path = './pretrained_models/LOLv1/best_SSIM.pth'
        elif ep.best_LPIPS:
            weight_path = './pretrained_models/LOLv1/best_LPIPS.pth'
        else:
            weight_path = './pretrained_models/LOLv1/best_PSNR.pth'

    elif ep.lol_v2_real:
        input_dir = './dataset/LOL/LOLv2-real/Test/Input'
        output_folder = './output/LOLv2_real/'
        alpha = 0.8
        if ep.best_SSIM:
            weight_path = './pretrained_models/LOLv2_Real/best_SSIM.pth'
        elif ep.best_LPIPS:
            weight_path = './pretrained_models/LOLv2_Real/best_LPIPS.pth'
        elif ep.best_GT_mean:
            weight_path = './pretrained_models/LOLv2_Real/best_PSNR.pth'
        else:
            weight_path = './pretrained_models/LOLv2_Real/best_PSNR.pth'

    elif ep.lol_v2_syn:
        input_dir = './dataset/LOL/LOLv2-synthetic/Test/Input'
        output_folder = './output/LOLv2_syn/'
        if ep.best_SSIM or ep.best_LPIPS:
            weight_path = './pretrained_models/LOLv2_Syn/best_SSIM_LPIPS.pth'
        else:
            weight_path = './pretrained_models/LOLv2_Syn/best_PSNR.pth'

    elif ep.SICE_grad:
        input_dir = './dataset/SICE/SICE_Grad'
        output_folder = './output/SICE_grad/'
        weight_path = './weights/SICE.pth'
        norm_size = False

    elif ep.SICE_mix:
        input_dir = './dataset/SICE/SICE_Mix'
        output_folder = './output/SICE_mix/'
        weight_path = './weights/SICE.pth'
        norm_size = False

    elif ep.fivek:
        input_dir = './dataset/FiveK/test/input'
        output_folder = './output/fivek/'
        weight_path = './weights/fivek.pth'
        norm_size = False

    elif ep.small:
        input_dir = './dataset/SMALL/val/low'
        output_folder = './output/SMALL/'
        use_small_loader = True
        if ep.perc:
            weight_path = './weights/SMALL/w_perc.pth'
        else:
            weight_path = './weights/best_PSNR.pth'
        norm_size = False

    elif ep.unpaired:
        if ep.DICM:
            input_dir = './dataset/UnPair/DICM'
            output_folder = './output/DICM/'
        elif ep.LIME:
            input_dir = './dataset/UnPair/LIME'
            output_folder = './output/LIME/'
        elif ep.MEF:
            input_dir = './dataset/UnPair/MEF'
            output_folder = './output/MEF/'
        elif ep.NPE:
            input_dir = './dataset/UnPair/NPE'
            output_folder = './output/NPE/'
        elif ep.VV:
            input_dir = './dataset/UnPair/VV'
            output_folder = './output/VV/'
        elif ep.custome:
            input_dir = ep.custome_path
            output_folder = './output/custome/'
        elif ep.input_dir:
            input_dir = ep.input_dir
            output_folder = './output/unpaired/'
        else:
            eval_parser.error("With --unpaired, specify a dataset flag (--DICM, --LIME, --MEF, --NPE, --VV, --custome) or --input_dir.")
        alpha = 1.0
        norm_size = False
        weight_path = ep.unpaired_weights

    elif ep.input_dir:
        input_dir = ep.input_dir
        output_folder = './output/custom/'
        weight_path = './pretrained_models/Unpaired/best_NIQE.pth'
        norm_size = False
        unpaired_mode = True
        alpha = 1.0

    else:
        eval_parser.error("Please specify a dataset flag (e.g., --lol, --lol_v2_real, --lol_v2_syn, --unpaired --LIME) or --input_dir.")

    if ep.input_dir:
        input_dir = ep.input_dir
    if ep.output_dir:
        output_folder = ep.output_dir
    if ep.weight:
        weight_path = ep.weight
    if ep.alpha is not None:
        alpha = ep.alpha
    elif alpha is None:
        alpha = 1.0

    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Pretrained weight file not found: {weight_path}")

    if use_small_loader:
        eval_dataset = get_small_eval_set(input_dir)
    elif norm_size:
        eval_dataset = get_eval_set(input_dir)
    else:
        eval_dataset = get_SICE_eval_set(input_dir)

    eval_data = DataLoader(dataset=eval_dataset, num_workers=num_workers, batch_size=1, shuffle=False)
    eval_net = CIDNet().to(device)
    eval(eval_net, eval_data, weight_path, output_folder, norm_size=norm_size, LOL=ep.lol, v2=ep.lol_v2_real, unpaired=unpaired_mode, alpha=alpha, gamma=ep.gamma)
