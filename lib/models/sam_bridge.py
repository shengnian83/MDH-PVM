"""Training decoder bridge; frozen weights still pass input gradients."""
import torch


def run_decoder(sam, backbone, box_prompt, image_embeddings=None):
    sparse, dense = sam.sam_prompt_encoder(points=None, boxes=box_prompt, masks=None)
    # forward_image already projects conv_s0/conv_s1 in the pinned SAM2.
    high_res = backbone['backbone_fpn'][:2] if sam.use_high_res_features_in_sam else None
    return sam.sam_mask_decoder(
        image_embeddings=backbone['vision_features'] if image_embeddings is None else image_embeddings,
        image_pe=sam.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=False, repeat_image=False, high_res_features=high_res,
    )[0]


def perturb_boxes(boxes, max_shift=.10, max_scale=.15):
    size = boxes[:, 2:]-boxes[:, :2]
    center = (boxes[:, :2]+boxes[:, 2:])/2
    active = (torch.rand(len(boxes), 1, device=boxes.device) >= .5)
    shift = (torch.rand_like(size)*2-1)*max_shift*size*active
    scale = 1+(torch.rand_like(size)*2-1)*max_scale*active
    lo = (center+shift-size*scale/2).clamp(0, 1023)
    hi = (center+shift+size*scale/2).clamp(1, 1024)
    hi = torch.maximum(hi, lo+1).clamp(max=1024)
    return torch.cat([lo, hi], 1)
