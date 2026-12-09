"""Train added spectral parameters with the three-group TBA objective."""
import argparse
import csv
import json
import math
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader

from lib.utils.model import adapter_options, fusion_args, build_adapters, load_checkpoint, load_adapter_weights
from lib.test.rmb import RMBOptions
from dataclasses import asdict
from lib.train.dataset import HOTChallengeDataset, MultiDomainBatchSampler
from lib.utils.losses import tba_loss
from lib.models.sam_bridge import perturb_boxes, run_decoder
from lib.models.spectral import safe_fuse


def seed_worker(_):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-root', required=True, help='The annual challenge training split')
    parser.add_argument('--sam2-checkpoint', required=True)
    parser.add_argument('--sam2-config', default='configs/sam2.1/sam2.1_hiera_l.yaml', help='Configuration name from the installed official SAM2 package')
    parser.add_argument('--epochs', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--warmup-fraction', type=float, default=0.2)
    parser.add_argument('--output', required=True)
    parser.add_argument('--init', help='Initialize adapter weights only; use --resume for an interrupted run')
    parser.add_argument('--resume', help='Resume full optimizer/scheduler/RNG state from this release')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--grad-accum-steps', type=int, default=1)
    args = parser.parse_args()
    if args.init and args.resume:
        parser.error('--init and --resume are mutually exclusive')
    if args.workers < 0 or args.grad_accum_steps < 1:
        parser.error('workers must be nonnegative and grad-accum-steps positive')
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('epochs, batch-size and lr must be positive')
    if args.weight_decay < 0 or not 0 <= args.warmup_fraction <= 1:
        parser.error('weight-decay must be nonnegative and warmup-fraction within [0, 1]')
    if not torch.cuda.is_available():
        raise RuntimeError('Full training requires a CUDA GPU')
    # Save runtime metadata with weights; backbone YAML is resolved by official SAM2.
    config = dict(sam2_config=args.sam2_config, epochs=args.epochs, batch_size=args.batch_size,
                  learning_rate=args.lr, weight_decay=args.weight_decay,
                  warmup_fraction=args.warmup_fraction, norm_protocol='domain_specific',
                  model=adapter_options(), rmb=asdict(RMBOptions()))
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError('Use a fresh output directory or --resume')
    output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = HOTChallengeDataset(args.train_root)
    sampler = MultiDomainBatchSampler(dataset, args.batch_size, seed=args.seed)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.workers, pin_memory=True,
                        worker_init_fn=seed_worker, generator=torch.Generator())
    # Import after argument parsing so --help works without SAM2 installed.
    from sam2.build_sam import build_sam2
    sam = build_sam2(config['sam2_config'], args.sam2_checkpoint, device='cuda').eval()
    sam.requires_grad_(False)
    prompter, adapters = build_adapters(config, 'cuda')
    if args.init:
        load_adapter_weights(load_checkpoint(args.init), prompter, adapters)
    parameters = list(prompter.parameters())+list(adapters.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=config['learning_rate'], weight_decay=config['weight_decay'])
    steps_per_epoch = math.ceil(len(loader)/args.grad_accum_steps)
    total_steps = config['epochs']*steps_per_epoch
    warmup_steps = max(1, int(total_steps*config['warmup_fraction']))
    def lr_multiplier(step):
        if step < warmup_steps:
            return .1+.9*step/warmup_steps
        progress = min(1., (step-warmup_steps)/max(1,total_steps-warmup_steps))
        return .5*(1+math.cos(math.pi*progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    start = 0
    run_shape = dict(seed=args.seed, batches=len(loader), grad_accum_steps=args.grad_accum_steps,
                     train_root=str(Path(args.train_root).resolve()))
    if args.resume:
        saved = load_checkpoint(args.resume)
        saved_config = dict(saved['config'])
        saved_config.pop('benchmark', None)
        if saved_config != config or saved['run_shape'] != run_shape:
            raise ValueError('Resume requires the original config, seed, split and batch schedule')
        load_adapter_weights(saved, prompter, adapters)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        scaler.load_state_dict(saved['scaler'])
        torch.set_rng_state(saved['rng_torch'])
        torch.cuda.set_rng_state_all(saved['rng_cuda'])
        random.setstate(saved['rng_python'])
        start = saved['epoch']
    from inspect import signature
    gate_warmup_epochs = signature(tba_loss).parameters['gate_warmup_epochs'].default
    fuse_args = fusion_args(config)
    with (output/'training_log.csv').open('a', newline='', encoding='utf-8') as logfile:
        writer = None
        for epoch in range(start, config['epochs']):
            sampler.set_epoch(epoch)
            loader.generator.manual_seed(args.seed+epoch)
            prompter.train()
            adapters.train()
            for name, param in prompter.named_parameters():
                if 'sample_roi_gate_mlp' in name:
                    param.requires_grad_(epoch >= gate_warmup_epochs)
            optimizer.zero_grad(set_to_none=True)
            sums = {}
            for batch_idx, batch in enumerate(loader):
                image, hsi = batch['image'].cuda(), batch['hsi_cube'].cuda()
                gt, domain_idx = batch['box_prompt'].cuda(), batch['domain_idx'].cuda()
                domain = batch['domain_name'][0]
                prompt = perturb_boxes(batch['box_prev'].cuda())
                with torch.autocast('cuda', dtype=amp_dtype):
                    with torch.no_grad():
                        backbone = sam.forward_image(image)
                        teacher = run_decoder(sam, backbone, prompt)
                    feat = backbone['vision_features']
                    spectral, _, diag = prompter(hsi, domain_idx, feat, prompt, True)
                    fused, _ = safe_fuse(feat, spectral, prompter, adapters[domain], domain, diag, fuse_args)
                    student = run_decoder(sam, backbone, prompt, fused)
                    off = None
                    if epoch >= gate_warmup_epochs:
                        with torch.no_grad():
                            global_prompt, _, off_diag = prompter(hsi, domain_idx, feat, None, True)
                            off_feat, _ = safe_fuse(feat, global_prompt, prompter, adapters[domain], domain, off_diag, fuse_args)
                            off = run_decoder(sam, backbone, prompt, off_feat)
                    loss, terms = tba_loss(student, teacher, gt, prompt, diag, domain, epoch, off)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss at epoch {epoch+1}, batch {batch_idx+1}')
                group_start = batch_idx//args.grad_accum_steps*args.grad_accum_steps
                group_size = min(args.grad_accum_steps, len(loader)-group_start)
                scaler.scale(loss/group_size).backward()
                if (batch_idx+1)%args.grad_accum_steps == 0 or batch_idx+1 == len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                for key, value in terms.items():
                    sums[key] = sums.get(key, 0.)+float(value.detach())
                if (batch_idx+1)%20 == 0:
                    print(f'epoch={epoch+1}/{config["epochs"]} batch={batch_idx+1}/{len(loader)} loss={float(loss.detach()):.5f}', flush=True)
            state = dict(format_version=1, epoch=epoch+1, config=config, run_shape=run_shape,
                         prompter=prompter.state_dict(), post_adapters=adapters.state_dict(),
                         optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                         rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                         rng_python=random.getstate())
            checkpoint = output/f'epoch_{epoch+1:03d}.pth'
            torch.save(state, checkpoint)
            torch.save(state, output/'last.pth')
            row = dict(epoch=epoch+1, **{k:v/len(loader) for k,v in sums.items()})
            if writer is None:
                writer = csv.DictWriter(logfile, fieldnames=list(row))
                if logfile.tell() == 0:
                    writer.writeheader()
            writer.writerow(row); logfile.flush()
            print(json.dumps(row), flush=True)
