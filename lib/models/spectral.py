"""RMSA prompt construction and SPSF bounded residual fusion."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from torchvision.ops import roi_align

def expand_xyxy_1024(boxes, scale=1.0, img_size=1024.0):
    if scale is None or scale == 1.0: return boxes
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    w = (x2 - x1).clamp_min(1.0)
    h = (y2 - y1).clamp_min(1.0)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    nw = w * scale
    nh = h * scale
    return torch.stack([(cx - 0.5 * nw).clamp(0.0, img_size), (cy - 0.5 * nh).clamp(0.0, img_size), (cx + 0.5 * nw).clamp(0.0, img_size), (cy + 0.5 * nh).clamp(0.0, img_size)], dim=1)

def make_roi_mask_1024_to_feat(roi_box, feat_h, feat_w, device, dtype, expand_scale=1.5):
    if roi_box.dim() == 3: roi_box = roi_box[:, 0, :]
    roi_box = expand_xyxy_1024(roi_box.float(), scale=expand_scale, img_size=1024.0)
    B = roi_box.shape[0]
    mask = torch.zeros((B, 1, feat_h, feat_w), device=device, dtype=dtype)
    scale_x = feat_w / 1024.0
    scale_y = feat_h / 1024.0
    boxes = roi_box.clone()
    boxes[:, [0, 2]] *= scale_x
    boxes[:, [1, 3]] *= scale_y

    for b in range(B):
        x1 = int(torch.floor(boxes[b, 0]).clamp(0, feat_w - 1).item())
        y1 = int(torch.floor(boxes[b, 1]).clamp(0, feat_h - 1).item())
        x2 = int(torch.ceil(boxes[b, 2]).clamp(1, feat_w).item())
        y2 = int(torch.ceil(boxes[b, 3]).clamp(1, feat_h).item())
        if x2 > x1 and y2 > y1: mask[b, :, y1:y2, x1:x2] = 1.0

    mask = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1)
    return mask.clamp(0.0, 1.0)

def masked_mean_feat(feat, mask, eps=1e-6):
    feat = feat.float()
    mask = mask.to(device=feat.device, dtype=torch.float32)
    denom = mask.sum(dim=(2, 3)).clamp_min(eps)
    return (feat * mask).sum(dim=(2, 3)) / denom

def masked_energy_vec(feat, mask, eps=1e-6):
    feat = feat.float()
    mask = mask.to(device=feat.device, dtype=torch.float32)
    energy_map = feat.abs().mean(dim=1, keepdim=True)
    denom = mask.sum(dim=(2, 3)).clamp_min(eps)
    energy = (energy_map * mask).sum(dim=(2, 3)) / denom
    return energy.squeeze(1)

def safe_bg_mask_from_roi(roi_mask, min_bg=1e-6):
    bg_mask = 1.0 - roi_mask
    bg_sum = bg_mask.sum(dim=(2, 3), keepdim=True)
    fallback = torch.ones_like(bg_mask)
    return torch.where(bg_sum <= min_bg, fallback, bg_mask)

class NewResidualStem2D(nn.Module):
    def __init__(self, in_ch, out_ch, hidden_ch=None, stem_scale=0.05):
        super().__init__()
        hidden_ch = hidden_ch or max(in_ch, out_ch)
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.res = nn.Sequential(nn.Conv2d(out_ch, hidden_ch, 1, bias=True), nn.GELU(), nn.Conv2d(hidden_ch, out_ch, 1, bias=True))
        self.stem_scale = stem_scale
        nn.init.zeros_(self.res[-1].weight); nn.init.zeros_(self.res[-1].bias)
    def forward(self, x): return self.proj(x) + self.stem_scale * self.res(self.proj(x))

class NewResidualNIRStem(nn.Module):
    def __init__(self, in_ch=24, out_ch=15, stem_scale=0.5):
        super().__init__()
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.main = nn.Sequential(nn.Conv2d(in_ch, in_ch, 1, bias=True), nn.GELU(), nn.Conv2d(in_ch, out_ch, 1, bias=False))
        self.stem_scale = stem_scale
        nn.init.dirac_(self.skip.weight); nn.init.normal_(self.main[0].weight, 0., 0.02); nn.init.zeros_(self.main[0].bias); nn.init.normal_(self.main[2].weight, 0., 0.01)
    def forward(self, x): return self.skip(x) + self.stem_scale * self.main(x)

class NewPreDomainAdapter2D(nn.Module):
    def __init__(self, channels=15, reduction=4, init_bias=0.0):
        super().__init__()
        self.down = nn.Conv2d(channels, max(channels//reduction, 4), 1)
        self.act, self.up = nn.GELU(), nn.Conv2d(max(channels//reduction, 4), channels, 1)
        nn.init.zeros_(self.up.weight); nn.init.constant_(self.up.bias, init_bias)
    def forward(self, x): return x + self.up(self.act(self.down(x)))

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction=4, temperature=1.5):
        super().__init__()
        self.T, self.conv = temperature, nn.Sequential(nn.Conv2d(in_channels, max(in_channels//reduction, 4), 1), nn.ReLU(inplace=True), nn.Conv2d(max(in_channels//reduction, 4), in_channels, 1))
    def forward(self, x):
        logits = self.conv(x)
        w = 0.5 * F.softmax(logits / self.T, dim=1) + 0.5 * torch.sigmoid(logits)
        w = (w / (w.sum(dim=1, keepdim=True) + 1e-6)) * w.shape[1]
        return x * w, w

class SpectralEncoder(nn.Module):
    def __init__(self, in_channels=15, embed_dim=256):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(in_channels, 64, 3, stride=2, padding=1), nn.GroupNorm(16, 64), nn.GELU())
        self.block2 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(16, 128), nn.GELU())
        self.block3 = nn.Sequential(nn.Conv2d(128, embed_dim, 3, padding=1), nn.GroupNorm(32, embed_dim), nn.GELU())
    def forward(self, x): return self.block3(self.block2(self.block1(x)))

class SPSFPostAdapter(nn.Module):
    def __init__(self, channels=256, reduction=4, mod_scale=0.1):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.down, self.act, self.up, self.mod_scale = nn.Conv2d(channels, max(channels//reduction, 32), 1), nn.GELU(), nn.Conv2d(max(channels//reduction, 32), channels, 1), mod_scale
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)
    def forward(self, x): return self.norm(x) + self.mod_scale * self.up(self.act(self.down(x)))

class RMSA(nn.Module):
    def __init__(
        self,
        embed_dim=256,
        shared_C=15,
        alpha_init=0.05,
        alpha_max=0.06,

        enable_roi_spatial_gate=True,
        roi_outside_keep=0.5,
        roi_gate_expand=1.5,
        roi_gate_init=-1.0,

        enable_sample_roi_gate=True,
        sample_gate_hidden=128,
        sample_gate_init_bias=1.0,
        sample_gate_min=0.30,

        enable_roi_delta_branch=True,
        roi_delta_scale=0.05,
        roi_delta_use_gate=True,
    ):
        super().__init__()
        self.stem_vis = NewResidualStem2D(15, shared_C, hidden_ch=15, stem_scale=0.05)
        self.stem_nir = NewResidualNIRStem(in_ch=24, out_ch=shared_C, stem_scale=0.5)
        self.stem_rednir = NewResidualStem2D(15, shared_C, hidden_ch=15, stem_scale=0.08)

        self.pre_adapters = nn.ModuleDict({
            "HSI-VIS": NewPreDomainAdapter2D(shared_C, init_bias=0.0),
            "HSI-NIR": NewPreDomainAdapter2D(shared_C, init_bias=0.01),
            "HSI-RedNIR": NewPreDomainAdapter2D(shared_C, init_bias=0.005)
        })

        self.channel_attn = ChannelAttention(shared_C)
        self.encoder = SpectralEncoder(shared_C, embed_dim)
        self.align_proj = nn.Conv2d(embed_dim, embed_dim, 1)
        self.align_norm = nn.GroupNorm(32, embed_dim)

        self.sample_alpha_mlp = nn.Sequential(nn.Linear(embed_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.sample_alpha_mlp[-1].weight); nn.init.zeros_(self.sample_alpha_mlp[-1].bias)

        if not 0 < alpha_init < alpha_max:
            raise ValueError("Require 0 < alpha_init < alpha_max")
        if not 0 <= sample_gate_min < 1:
            raise ValueError("Require 0 <= sample_gate_min < 1")
        init_logit = math.log(alpha_init / (alpha_max - alpha_init))
        self.alpha_logits = nn.ParameterDict({
            "HSI-VIS": nn.Parameter(torch.tensor(init_logit)),
            "HSI-NIR": nn.Parameter(torch.tensor(init_logit)),
            "HSI-RedNIR": nn.Parameter(torch.tensor(init_logit))
        })
        self.gamma_raw = nn.ParameterDict({
            "HSI-VIS": nn.Parameter(torch.tensor(0.0)),
            "HSI-NIR": nn.Parameter(torch.tensor(0.0)),
            "HSI-RedNIR": nn.Parameter(torch.tensor(0.0))
        })

        self.enable_roi_spatial_gate = enable_roi_spatial_gate
        self.roi_outside_keep = roi_outside_keep
        self.roi_gate_expand = roi_gate_expand

        self.roi_gate_logits = nn.ParameterDict({
            "HSI-VIS": nn.Parameter(torch.tensor(float(roi_gate_init))),
            "HSI-NIR": nn.Parameter(torch.tensor(float(roi_gate_init))),
            "HSI-RedNIR": nn.Parameter(torch.tensor(float(roi_gate_init))),
        })

        self.enable_sample_roi_gate = enable_sample_roi_gate
        self.sample_gate_hidden = sample_gate_hidden
        self.sample_gate_init_bias = sample_gate_init_bias
        self.sample_gate_min = float(sample_gate_min)
        self.sample_gate_override = None  # 可选：debug / warmup 时强制指定 sample gate。

        self.sample_roi_gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 3 + 4, sample_gate_hidden),
            nn.LayerNorm(sample_gate_hidden),
            nn.GELU(),
            nn.Linear(sample_gate_hidden, sample_gate_hidden // 2),
            nn.GELU(),
            nn.Linear(sample_gate_hidden // 2, 1),
        )

        nn.init.zeros_(self.sample_roi_gate_mlp[-1].weight)
        nn.init.constant_(self.sample_roi_gate_mlp[-1].bias, float(sample_gate_init_bias))

        self.enable_roi_delta_branch = bool(enable_roi_delta_branch)
        self.roi_delta_scale = float(roi_delta_scale)
        self.roi_delta_use_gate = bool(roi_delta_use_gate)
        hidden_delta = max(embed_dim // 4, 64)
        self.roi_delta_head = nn.Sequential(
            nn.Conv2d(embed_dim, hidden_delta, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_delta, embed_dim, 1, bias=True),
        )

        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and not any(x in name for x in ['stem', 'pre_adapters']):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

        nn.init.zeros_(self.roi_delta_head[-1].weight)
        nn.init.zeros_(self.roi_delta_head[-1].bias)

    def get_gamma(self, domain_name):
        return torch.clamp(torch.sigmoid(self.gamma_raw[domain_name]), min=0.05)

    def _get_domain_info(self, domain_idx):
        if isinstance(domain_idx, torch.Tensor):
            if domain_idx.numel() == 0 or not torch.all(domain_idx == domain_idx.flatten()[0]):
                raise ValueError("RMSA requires one known domain per batch")
            c_dom = int(domain_idx.flatten()[0].item())
        else:
            c_dom = int(domain_idx)
        if c_dom not in (0, 1, 2):
            raise ValueError("Unknown spectral domain")
        return {0: "HSI-VIS", 1: "HSI-NIR", 2: "HSI-RedNIR"}[c_dom], c_dom

    def pool_box_feature(self, feat, boxes_xyxy, out_size=(1, 1), img_size=1024.0):
        if boxes_xyxy.dim() == 2: boxes_xyxy = boxes_xyxy.unsqueeze(1)
        B, C, H_f, W_f = feat.shape
        spatial_scale = W_f / float(img_size)

        feat_dtype = feat.dtype
        feat_f, boxes_f = feat.float(), boxes_xyxy.float()

        rois = []
        for i in range(B):
            batch_inds = torch.full((boxes_f.shape[1], 1), i, dtype=torch.float32, device=feat.device)
            rois.append(torch.cat([batch_inds, boxes_f[i]], dim=1))
        rois = torch.cat(rois, dim=0)

        pooled = roi_align(feat_f, rois, output_size=out_size, spatial_scale=spatial_scale, aligned=True)
        return pooled.to(feat_dtype).view(B, boxes_xyxy.shape[1], C)

    def forward(self, hsi_cube, domain_idx, rgb_feat=None, roi_box=None, return_diagnostics=False):
        domain_name, c_dom = self._get_domain_info(domain_idx)
        stem = self.stem_vis if c_dom==0 else (self.stem_nir if c_dom==1 else self.stem_rednir)

        hsi_weighted, channel_weights = self.channel_attn(self.pre_adapters[domain_name](stem(hsi_cube)))
        pure_prompt = self.align_norm(self.align_proj(self.encoder(hsi_weighted)))

        roi_box_for_use = roi_box
        if roi_box_for_use is not None and roi_box_for_use.dim() == 3:
            roi_box_for_use = roi_box_for_use[:, 0, :]

        diag = {}
        if self.enable_roi_spatial_gate and roi_box_for_use is not None:
            roi_mask = make_roi_mask_1024_to_feat(
                roi_box_for_use, pure_prompt.shape[-2], pure_prompt.shape[-1],
                pure_prompt.device, pure_prompt.dtype, expand_scale=getattr(self, "roi_gate_expand", 1.5)
            )

            bg_mask = safe_bg_mask_from_roi(roi_mask)
            domain_gate = torch.sigmoid(self.roi_gate_logits[domain_name])

            roi_feat = masked_mean_feat(pure_prompt, roi_mask)
            bg_feat = masked_mean_feat(pure_prompt, bg_mask)
            diff_feat = torch.abs(roi_feat - bg_feat)

            roi_energy_vec = masked_energy_vec(pure_prompt, roi_mask)
            bg_energy_vec = masked_energy_vec(pure_prompt, bg_mask)

            energy_ratio = roi_energy_vec / (bg_energy_vec + 1e-6)
            log_energy_ratio = torch.log(energy_ratio.clamp_min(1e-6))
            roi_area_vec = roi_mask.mean(dim=(1, 2, 3))

            energy_stats = torch.stack([
                roi_energy_vec.float(),
                bg_energy_vec.float(),
                log_energy_ratio.float(),
                roi_area_vec.float(),
            ], dim=1)

            if self.enable_sample_roi_gate:
                gate_in = torch.cat([
                    roi_feat.float(),
                    bg_feat.float(),
                    diff_feat.float(),
                    energy_stats,
                ], dim=1)

                with torch.autocast(device_type=gate_in.device.type, enabled=False):
                    gate_logit = self.sample_roi_gate_mlp(gate_in.float())
                sample_gate_raw = torch.sigmoid(gate_logit)

                sample_gate = (
                    self.sample_gate_min
                    + (1.0 - self.sample_gate_min) * sample_gate_raw
                ).to(dtype=pure_prompt.dtype).view(-1, 1, 1, 1)
            else:
                sample_gate = torch.ones(pure_prompt.shape[0], 1, 1, 1, device=pure_prompt.device, dtype=pure_prompt.dtype)

            if self.sample_gate_override is not None:
                sample_gate = torch.full_like(sample_gate, float(self.sample_gate_override))

            final_gate = domain_gate.view(1, 1, 1, 1) * sample_gate

            gated_prompt = pure_prompt * (self.roi_outside_keep + (1.0 - self.roi_outside_keep) * roi_mask)
            pure_prompt = pure_prompt + final_gate * (gated_prompt - pure_prompt)

            if self.enable_roi_delta_branch and self.roi_delta_scale > 0.0:
                roi_delta_raw = self.roi_delta_head(pure_prompt)
                if self.roi_delta_use_gate:
                    delta_gate = final_gate
                else:
                    delta_gate = 1.0
                roi_delta = float(self.roi_delta_scale) * delta_gate * roi_mask * roi_delta_raw
                pure_prompt = pure_prompt + roi_delta

                prompt_abs = pure_prompt.detach().abs().mean().clamp_min(1e-6)
                diag_roi_delta_abs = roi_delta.detach().abs().mean()
                diag_roi_delta_raw_abs = roi_delta_raw.detach().abs().mean()
                diag_roi_delta_ratio = diag_roi_delta_abs / prompt_abs

                roi_delta_raw_abs_vec = roi_delta_raw.float().abs().mean(dim=(1, 2, 3))
                roi_delta_raw_l2_vec = roi_delta_raw.float().pow(2).mean(dim=(1, 2, 3))
            else:
                roi_delta = torch.zeros_like(pure_prompt)
                diag_roi_delta_abs = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
                diag_roi_delta_raw_abs = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
                diag_roi_delta_ratio = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
                roi_delta_raw_abs_vec = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
                roi_delta_raw_l2_vec = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)

            diag["roi_delta_abs"] = diag_roi_delta_abs
            diag["roi_delta_raw_abs"] = diag_roi_delta_raw_abs
            diag["roi_delta_ratio"] = diag_roi_delta_ratio
            diag["roi_delta_scale"] = torch.tensor(float(self.roi_delta_scale), device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_raw_abs_vec"] = roi_delta_raw_abs_vec
            diag["roi_delta_raw_l2_vec"] = roi_delta_raw_l2_vec
            diag["roi_delta_reg_vec"] = roi_delta_raw_abs_vec

            diag["roi_domain_gate"] = domain_gate.detach()
            diag["roi_sample_gate"] = sample_gate.detach().mean()
            diag["roi_final_gate"] = final_gate.detach().mean()
            diag["roi_gate_strength"] = final_gate.detach().mean()

            diag["roi_sample_gate_vec"] = sample_gate.view(sample_gate.shape[0])
            diag["roi_final_gate_vec"] = final_gate.view(final_gate.shape[0])
            if self.enable_sample_roi_gate:
                diag["roi_sample_gate_logit_vec"] = gate_logit.float().view(-1)
                diag["roi_sample_gate_raw_vec"] = sample_gate_raw.float().view(-1)
            else:
                diag["roi_sample_gate_logit_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
                diag["roi_sample_gate_raw_vec"] = torch.ones(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
            diag["sample_gate_min"] = torch.tensor(float(self.sample_gate_min), device=pure_prompt.device, dtype=torch.float32)
            diag["roi_mask_area"] = roi_mask.detach().mean()

            diag["roi_energy"] = roi_energy_vec.detach().mean()
            diag["bg_energy"] = bg_energy_vec.detach().mean()
            diag["roi_bg_energy_ratio"] = energy_ratio.detach().mean()

            diag["roi_energy_vec"] = roi_energy_vec
            diag["bg_energy_vec"] = bg_energy_vec

            diag["roi_outside_keep"] = torch.tensor(float(self.roi_outside_keep), device=pure_prompt.device, dtype=torch.float32)
            diag["roi_gate_expand"] = torch.tensor(float(self.roi_gate_expand), device=pure_prompt.device, dtype=torch.float32)

        else:
            diag["roi_domain_gate"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_sample_gate"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_final_gate"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_gate_strength"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_mask_area"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_energy"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["bg_energy"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_bg_energy_ratio"] = torch.tensor(0.0, device=pure_prompt.device)
            diag["roi_sample_gate_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=pure_prompt.dtype)
            diag["roi_final_gate_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=pure_prompt.dtype)
            diag["roi_sample_gate_logit_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
            diag["roi_sample_gate_raw_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
            diag["sample_gate_min"] = torch.tensor(float(self.sample_gate_min), device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_abs"] = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_raw_abs"] = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_ratio"] = torch.tensor(0.0, device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_scale"] = torch.tensor(float(self.roi_delta_scale), device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_raw_abs_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_raw_l2_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)
            diag["roi_delta_reg_vec"] = torch.zeros(pure_prompt.shape[0], device=pure_prompt.device, dtype=torch.float32)

        if roi_box_for_use is not None:
            pooled = self.pool_box_feature(pure_prompt, roi_box_for_use).squeeze(1)
        else:
            pooled = F.adaptive_avg_pool2d(pure_prompt, (1, 1)).flatten(1)

        alpha_sample = 0.7 + 0.6 * torch.sigmoid(self.sample_alpha_mlp(pooled))

        if rgb_feat is not None:
            if pure_prompt.shape[-2:] != rgb_feat.shape[-2:]:
                pure_prompt = F.interpolate(pure_prompt, size=rgb_feat.shape[-2:], mode="bilinear", align_corners=False)

        if return_diagnostics:
            diag["gamma"] = self.get_gamma(domain_name)
            diag["alpha_sample"] = alpha_sample
            return pure_prompt, pure_prompt, diag

        return pure_prompt, pure_prompt

    def set_sample_gate_override(self, value=None):
        """
        value=None: 正常使用 sample gate MLP。
        value=float: 强制 sample gate 为指定值，主要用于 ablation/debug。
        """
        self.sample_gate_override = value

    def fuse_raw_with_rgb(self, rgb_feat, hsi_cube, domain_idx, roi_box=None, return_diagnostics=False):
        if return_diagnostics:
            pure_prompt, fused_prompt, diag = self.forward(hsi_cube, domain_idx, rgb_feat, roi_box, return_diagnostics=True)
            return pure_prompt, fused_prompt, diag
        return self.forward(hsi_cube, domain_idx, rgb_feat, roi_box)[1]

def safe_fuse(rgb_feat, pure_prompt, prompter, post_adapter, domain_name, diag, args):
    raw_delta = prompter.get_gamma(domain_name) * post_adapter(pure_prompt)
    rgb_norm  = rgb_feat.float().norm(dim=1, keepdim=True).clamp_min(1e-6)
    delta_norm = raw_delta.float().norm(dim=1, keepdim=True).clamp_min(1e-6)

    alpha_max = getattr(args, "alpha_max", 0.08)
    alpha_domain = alpha_max * torch.sigmoid(prompter.alpha_logits[domain_name])
    alpha_sample = diag["alpha_sample"].view(-1, 1, 1, 1)

    alpha_eff = alpha_domain * alpha_sample

    raw_ratio = delta_norm / rgb_norm
    scale_bd = torch.clamp(alpha_eff / raw_ratio, max=1.0)
    bounded_delta = raw_delta * scale_bd

    diag_fuse = {
        "alpha_domain": alpha_domain.item() if hasattr(alpha_domain, "item") else float(alpha_domain),
        "alpha_sample": alpha_sample.mean().item(),
        "alpha_eff": alpha_eff.mean().item(),
        "raw_ratio": raw_ratio.mean().item(),
        "scale_bd": scale_bd.mean().item(),
        "bounded_ratio": (bounded_delta.norm(dim=1, keepdim=True) / rgb_norm).mean().item()
    }
    return rgb_feat + bounded_delta, diag_fuse
