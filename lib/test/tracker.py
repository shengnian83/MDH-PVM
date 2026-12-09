"""Sequential HOT tracking from a single first-frame initialization box."""
import argparse
from pathlib import Path
import numpy as np
import torch

from lib.utils.model import build_adapters, fusion_args, load_checkpoint, load_adapter_weights
from lib.train.dataset import DOMAINS, DOMAIN_TO_IDX, frame_paths, find_gt_path, read_initial_box, read_image
from lib.test.rmb import TrackState, select_box


def set_roi(predictor, xywh, width, height):
    x, y, w, h = xywh
    predictor.current_box_for_diag = torch.tensor([[x/width*1024, y/height*1024,
                                                   (x+w)/width*1024, (y+h)/height*1024]],
                                                 dtype=torch.float32, device=predictor.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True, help='One annual validation or test split')
    parser.add_argument('--checkpoint', required=True, help='MDH-PVM adapter checkpoint')
    parser.add_argument('--sam2-checkpoint', required=True)
    parser.add_argument('--sam2-config', help='Configuration name from the installed official SAM2 package')
    parser.add_argument('--output', required=True)
    parser.add_argument('--domain', choices=DOMAINS, help='Omit to run all three domains')
    parser.add_argument('--seq', help='Optional single-sequence debug run')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('Video tracking requires a CUDA GPU')
    saved = load_checkpoint(args.checkpoint)
    if 'config' not in saved:
        parser.error('This checkpoint has no model settings; initialize training with --init to create a checkpoint with metadata')
    config = saved['config']
    if args.sam2_config and args.sam2_config != config['sam2_config']:
        raise ValueError('The official SAM2 configuration must match the checkpoint backbone')
    from sam2.build_sam import build_sam2_video_predictor
    predictor = build_sam2_video_predictor(config['sam2_config'], args.sam2_checkpoint, device='cuda',
                    hydra_overrides_extra=['++model._target_=lib.models.video.MDHVideoPredictor'])
    prompter, adapters = build_adapters(config, 'cuda')
    load_adapter_weights(saved, prompter, adapters)
    prompter.eval(); adapters.eval(); predictor.eval()
    output = Path(args.output)
    if output.exists() and any(output.rglob('*.txt')) and not args.overwrite:
        raise FileExistsError('Predictions already exist; choose a new output or use --overwrite')
    output.mkdir(parents=True, exist_ok=True)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for domain in ((args.domain,) if args.domain else DOMAINS):
        rgb_root, hsi_root = Path(args.data_root)/f'{domain}-FalseColor', Path(args.data_root)/domain
        if not rgb_root.is_dir() or not hsi_root.is_dir():
            raise FileNotFoundError(f'Missing paired domain folders for {domain}')
        sequences = sorted(p for p in rgb_root.iterdir() if p.is_dir() and (args.seq is None or p.name == args.seq))
        if not sequences:
            raise ValueError(f'No requested sequences in {rgb_root}')
        domain_output = output/domain
        domain_output.mkdir(exist_ok=True)
        predictor.init_custom_modules(prompter, adapters, domain, config['norm_protocol'],
                                      torch.tensor([DOMAIN_TO_IDX[domain]], device='cuda'), fusion_args(config))
        predictor.hijack_decoder()
        for sequence in sequences:
            frames = frame_paths(sequence)
            if any(not p.stem.isdigit() or p.suffix.lower() not in ('.jpg', '.jpeg') for p in frames):
                raise ValueError('The pinned SAM2 video loader requires numerically named JPEG frames')
            initial = read_initial_box(find_gt_path(sequence))
            image = read_image(frames[0])
            if image is None:
                raise OSError(frames[0])
            height, width = image.shape[:2]
            state = TrackState(initial, width, height)
            predictions = []
            set_roi(predictor, initial, width, height)
            with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
                inference_state = predictor.init_state(video_path=str(sequence), hsi_path_root=str(hsi_root/sequence.name))
                x, y, w, h = initial
                predictor.add_new_points_or_box(inference_state, frame_idx=0, obj_id=1,
                                                box=np.asarray([x,y,x+w,y+h], dtype=np.float32))
                for frame_idx, _, logits in predictor.propagate_in_video(inference_state):
                    if frame_idx != len(predictions):
                        raise RuntimeError('Non-sequential prediction output')
                    if frame_idx == 0:
                        box = initial
                    else:
                        box, _ = select_box(logits, state, fusion_args(config))
                    predictions.append(box)
                    set_roi(predictor, state.last_safe_box, width, height)
                if len(predictions) != len(frames):
                    raise RuntimeError(f'Incomplete predictions: {sequence.name}')
                predictor.reset_state(inference_state)
                del inference_state
            target = domain_output/(sequence.name+'.txt')
            temporary = target.with_suffix('.tmp')
            np.savetxt(temporary, np.asarray(predictions), fmt='%.6f', delimiter=',')
            temporary.replace(target)
            print(f'{domain}/{sequence.name}: {len(predictions)} frames', flush=True)
            torch.cuda.empty_cache()
