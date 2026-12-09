"""HOT challenge mosaics, box annotations, and homogeneous domain batches."""
from pathlib import Path
import math
import random
import re

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

DOMAINS = ("HSI-VIS", "HSI-NIR", "HSI-RedNIR")
DOMAIN_TO_IDX = {d: i for i, d in enumerate(DOMAINS)}
GT_NAMES = ("groundtruth.txt", "groundturth_rect.txt", "groundtruth_rect.txt")
BAND_REGROUP_CONFIG = {
    "HSI-VIS": dict(pattern_size=4, hardware_max=65535., interleaved_order=[0,6,11,1,7,12,2,8,13,3,9,14,4,10,15]),
    "HSI-NIR": dict(pattern_size=5, hardware_max=1024., interleaved_order=[0,9,17,1,10,18,2,11,19,3,12,20,4,13,21,5,14,22,6,15,23,7,16,24]),
    "HSI-RedNIR": dict(pattern_size=4, hardware_max=1024., interleaved_order=[0,5,10,1,6,11,2,7,12,3,8,13,4,9,14]),
}


def read_image(path, flags=cv2.IMREAD_COLOR):
    """Decode through Python/NumPy I/O, including Unicode Windows paths."""
    encoded = np.fromfile(Path(path), dtype=np.uint8)
    image = cv2.imdecode(encoded, flags) if encoded.size else None
    if image is None:
        raise OSError(f'Cannot decode image: {path}')
    return image


def frame_paths(directory):
    paths = [p for p in Path(directory).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    paths.sort(key=lambda p: tuple((0, int(x)) if x.isdigit() else (1, x.lower())
                                 for x in re.split(r'(\d+)', p.stem)))
    if not paths:
        raise FileNotFoundError(f'No image frames: {directory}')
    if len({p.stem.lower() for p in paths}) != len(paths):
        raise ValueError(f'Duplicate frame stems: {directory}')
    return paths


def find_gt_path(directory):
    for name in GT_NAMES:
        p = Path(directory) / name
        if p.is_file():
            return p
    raise FileNotFoundError(f'Missing annotation file: {directory}')


def parse_box(line):
    """Parse four xywh values or four polygon corners; retain zero/absent boxes."""
    values = [float(x) for x in re.split(r'[,\s]+', line.strip()) if x]
    if len(values) not in (4, 8):
        raise ValueError(f'Expected 4 xywh values or 8 polygon coordinates: {line!r}')
    if not np.isfinite(values).all():
        raise ValueError('Non-finite annotation')
    if len(values) == 8:
        xs, ys = values[::2], values[1::2]
        values = [min(xs), min(ys), max(xs)-min(xs), max(ys)-min(ys)]
    return values


def read_gt_boxes(path):
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    return [parse_box(line) for line in lines]


def read_initial_box(path):
    # Deliberately read one annotation only. Later annotations belong to evaluation.
    with Path(path).open(encoding='utf-8-sig') as f:
        box = parse_box(f.readline())
    if box[2] <= 0 or box[3] <= 0:
        raise ValueError('The first frame must have a valid initialization box')
    return box


def preprocess_rgb(rgb_bgr, img_size=1024):
    if rgb_bgr is None:
        raise ValueError('Unreadable false-color image')
    rgb = cv2.resize(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB), (img_size, img_size))
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.
    mean = tensor.new_tensor([.485, .456, .406])[:, None, None]
    std = tensor.new_tensor([.229, .224, .225])[:, None, None]
    return (tensor - mean) / std


def preprocess_hsi(raw, domain_name, norm_protocol='domain_specific'):
    if domain_name not in BAND_REGROUP_CONFIG:
        raise ValueError(f'Unknown domain: {domain_name}')
    if norm_protocol not in ('domain_specific', 'uniform_1024'):
        raise ValueError(f'Unknown normalization: {norm_protocol}')
    if raw is None or raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError('Expected a readable, finite two-dimensional raw mosaic')
    cfg = BAND_REGROUP_CONFIG[domain_name]
    p = cfg['pattern_size']
    h, w = raw.shape
    hc, wc = h // p * p, w // p * p
    if min(hc, wc) < p:
        raise ValueError('Mosaic smaller than the sensor pattern')
    cube = raw[:hc, :wc].astype(np.float32).reshape(hc//p, p, wc//p, p)
    cube = cube.transpose(0, 2, 1, 3).reshape(hc//p, wc//p, p*p)
    cap = cfg['hardware_max'] if norm_protocol == 'domain_specific' else 1024.
    cube = np.clip(cube, 0., cap) / cap
    tensor = torch.from_numpy(cube).permute(2, 0, 1)[cfg['interleaved_order']]
    return F.adaptive_avg_pool2d(tensor[None], (256, 256))[0]


def xywh_to_1024(box, width, height):
    x, y, w, h = box
    result = torch.tensor([x/width, y/height, (x+w)/width, (y+h)/height]).float().clamp(0, 1) * 1024
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f'Box outside image or empty: {box}')
    return result


class HOTChallengeDataset(Dataset):
    def __init__(self, root, domains=DOMAINS, pair_gap_range=(1, 3), norm_protocol='domain_specific'):
        self.root, self.domains = Path(root), tuple(domains)
        self.pair_gap_range = pair_gap_range
        self.norm_protocol = norm_protocol
        if not 1 <= pair_gap_range[0] <= pair_gap_range[1]:
            raise ValueError('Require 1 <= pair_gap_min <= pair_gap_max')
        self.samples, self.sequence_samples = [], {}
        self.domain_to_indices = {d: [] for d in self.domains}
        for domain in self.domains:
            rgb_root, hsi_root = self.root / f'{domain}-FalseColor', self.root / domain
            if not rgb_root.is_dir() or not hsi_root.is_dir():
                raise FileNotFoundError(f'Expected paired domain folders: {rgb_root}, {hsi_root}')
            for seq in sorted(p for p in rgb_root.iterdir() if p.is_dir()):
                frames, boxes = frame_paths(seq), read_gt_boxes(find_gt_path(seq))
                if len(frames) != len(boxes):
                    raise ValueError(f'Frame/annotation count mismatch: {seq}')
                key = (domain, seq.name)
                self.sequence_samples[key] = {}
                for frame_idx, (rgb, box) in enumerate(zip(frames, boxes)):
                    hsi = hsi_root / seq.name / (rgb.stem + '.png')
                    if not hsi.is_file():
                        raise FileNotFoundError(hsi)
                    if box[2] <= 0 or box[3] <= 0:
                        continue
                    i = len(self.samples)
                    self.samples.append(dict(domain=domain, rgb=rgb, hsi=hsi, bbox=box,
                                             seq_key=key, frame_idx=frame_idx))
                    self.sequence_samples[key][frame_idx] = i
                    self.domain_to_indices[domain].append(i)
            if not self.domain_to_indices[domain]:
                raise ValueError(f'No valid training frames for {domain}')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        image = read_image(s['rgb'])
        raw = read_image(s['hsi'], cv2.IMREAD_UNCHANGED)
        if image is None or raw is None:
            raise OSError(f'Unreadable paired frame: {s["rgb"]}, {s["hsi"]}')
        h, w = image.shape[:2]
        seq = self.sequence_samples[s['seq_key']]
        candidates = [seq[s['frame_idx']-gap] for gap in range(self.pair_gap_range[0], self.pair_gap_range[1]+1)
                      if s['frame_idx']-gap in seq]
        prev = self.samples[random.choice(candidates)] if candidates else s
        return dict(image=preprocess_rgb(image),
                    hsi_cube=preprocess_hsi(raw, s['domain'], self.norm_protocol),
                    box_prompt=xywh_to_1024(s['bbox'], w, h),
                    box_prev=xywh_to_1024(prev['bbox'], w, h),
                    domain_idx=torch.tensor(DOMAIN_TO_IDX[s['domain']]),
                    domain_name=s['domain'],
                    delta_t=torch.tensor(s['frame_idx']-prev['frame_idx']))


class MultiDomainBatchSampler(Sampler):
    """Choose a domain per batch; sample within it, cycling shuffled frames."""
    def __init__(self, dataset, batch_size, domain_weights=None, seed=0, max_batches=None):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.dataset, self.batch_size, self.seed, self.epoch = dataset, batch_size, seed, 0
        weights = domain_weights or dict(zip(DOMAINS, (2., 3., 2.)))
        self.domains = tuple(dataset.domains)
        probs = np.asarray([weights[d] for d in self.domains], dtype=float)
        if not np.isfinite(probs).all() or (probs <= 0).any():
            raise ValueError('Domain weights must be finite and positive')
        self.probs = probs / probs.sum()
        self.num_batches = math.ceil(len(dataset) / batch_size)
        if max_batches is not None:
            if max_batches < 1:
                raise ValueError('max_batches must be positive')
            self.num_batches = min(self.num_batches, max_batches)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        queues = {d: [] for d in self.domains}
        for _ in range(len(self)):
            domain = str(rng.choice(self.domains, p=self.probs))
            batch = []
            for _ in range(self.batch_size):
                if not queues[domain]:
                    queues[domain] = list(rng.permutation(self.dataset.domain_to_indices[domain]))
                batch.append(int(queues[domain].pop()))
            yield batch
