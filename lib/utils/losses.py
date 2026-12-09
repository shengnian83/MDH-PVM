"""Differentiable SoftBox and the manuscript's TBA objective."""
import torch
import torch.nn.functional as F


def soft_box_from_mask_logits(mask_logits, roi_boxes=None, img_size=1024, tau=25., eps=1e-6, expand_scale=2.):
    logits = mask_logits.float()
    if logits.ndim == 4:
        if logits.shape[1] != 1:
            raise ValueError('Expected one target channel')
        logits = logits[:, 0]
    if logits.ndim != 3 or img_size < 2 or tau <= 0 or expand_scale <= 0:
        raise ValueError('Expected [B,H,W] or [B,1,H,W] logits and positive scales')
    prob = torch.sigmoid(logits)
    b, h, w = prob.shape
    x = torch.linspace(0., 1., w, device=prob.device)
    y = torch.linspace(0., 1., h, device=prob.device)
    mx = my = None
    if roi_boxes is not None:
        boxes = roi_boxes.to(device=prob.device, dtype=torch.float32)
        if boxes.shape != (b, 4) or not torch.isfinite(boxes).all() or (boxes[:, 2:] <= boxes[:, :2]).any():
            raise ValueError('ROI boxes must be finite, ordered [B,4] xyxy boxes')
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = (boxes[:, 2:] - boxes[:, :2]) * expand_scale
        low, high = (center-size/2).clamp(0, img_size), (center+size/2).clamp(0, img_size)
        mx = (x[None]*img_size >= low[:, 0:1]) & (x[None]*img_size <= high[:, 0:1])
        my = (y[None]*img_size >= low[:, 1:2]) & (y[None]*img_size <= high[:, 1:2])
        # A sub-grid ROI still needs one valid coordinate on each axis.
        for mask, coords, axis in ((mx, x, 0), (my, y, 1)):
            empty = ~mask.any(1)
            nearest = (coords[None]*img_size - center[:, axis:axis+1]).abs().argmin(1)
            mask[empty, nearest[empty]] = True
        prob = prob * (my[:, :, None] & mx[:, None, :])
    lx = prob.amax(1).clamp_min(eps).log()
    ly = prob.amax(2).clamp_min(eps).log()
    if mx is not None:
        lx, ly = lx.masked_fill(~mx, -1e4), ly.masked_fill(~my, -1e4)
    left = (F.softmax(lx-tau*x[None], 1)*x).sum(1)*img_size
    right = (F.softmax(lx+tau*x[None], 1)*x).sum(1)*img_size
    top = (F.softmax(ly-tau*y[None], 1)*y).sum(1)*img_size
    bottom = (F.softmax(ly+tau*y[None], 1)*y).sum(1)*img_size
    x1 = torch.minimum(left, right).clamp(0., img_size-2.)
    y1 = torch.minimum(top, bottom).clamp(0., img_size-2.)
    x2 = torch.maximum(torch.maximum(left, right), x1+2.).clamp(2., img_size)
    y2 = torch.maximum(torch.maximum(top, bottom), y1+2.).clamp(2., img_size)
    return torch.stack([x1, y1, x2, y2], 1)


def box_area(boxes):
    return (boxes[:, 2]-boxes[:, 0]).clamp_min(0) * (boxes[:, 3]-boxes[:, 1]).clamp_min(0)


def generalized_box_iou_diag(boxes1, boxes2, eps=1e-6):
    lo, hi = torch.maximum(boxes1[:, :2], boxes2[:, :2]), torch.minimum(boxes1[:, 2:], boxes2[:, 2:])
    inter = (hi-lo).clamp_min(0).prod(1)
    union = (box_area(boxes1)+box_area(boxes2)-inter).clamp_min(eps)
    clo, chi = torch.minimum(boxes1[:, :2], boxes2[:, :2]), torch.maximum(boxes1[:, 2:], boxes2[:, 2:])
    enclosing = (chi-clo).clamp_min(0).prod(1).clamp_min(eps)
    return inter/union - (enclosing-union)/enclosing


def soft_box_giou_loss(mask_logits, gt_box_xyxy, roi_boxes=None, img_size=1024, tau=25., expand_scale=2.):
    pred = soft_box_from_mask_logits(mask_logits, roi_boxes, img_size, tau, expand_scale=expand_scale)
    giou = generalized_box_iou_diag(pred/img_size, gt_box_xyxy.float()/img_size)
    return 1.-giou, pred, giou


def compute_box_center_size_l1(pred_box_xyxy, gt_box_xyxy, img_size=1024.):
    def geom(box):
        return torch.cat([(box[:, :2]+box[:, 2:])/2, box[:, 2:]-box[:, :2]], 1)/img_size
    # The manuscript writes an L1 norm: sum the four coordinates per sample.
    return F.l1_loss(geom(pred_box_xyxy), geom(gt_box_xyxy), reduction='none').sum(1)


def bbox_to_mask(boxes, height, width, img_size=1024.):
    mask = boxes.new_zeros((len(boxes), 1, height, width), dtype=torch.float32)
    for i, box in enumerate(boxes):
        x1 = max(0, min(width, int(box[0].item()*width/img_size)))
        y1 = max(0, min(height, int(box[1].item()*height/img_size)))
        x2 = max(0, min(width, int(box[2].item()*width/img_size)))
        y2 = max(0, min(height, int(box[3].item()*height/img_size)))
        mask[i, :, y1:y2, x1:x2] = 1
    return mask


def tba_loss(student, teacher, gt_boxes, roi_boxes, diag, domain, epoch,
             off_logits=None, lambda_cs=.2, tau=25., expand_scale=2., gate_warmup_epochs=1):
    """Return a scalar and connected scalar terms; epoch is zero-based.

    Teacher and ROI-off references are detached even if callers supply graphs.
    No Anchor, RGB-advantage hinge, ROI-gain hinge or alpha-ceiling penalty.
    """
    target = bbox_to_mask(gt_boxes, *student.shape[-2:])
    logits = student.float()
    prob = logits.sigmoid()
    pix = F.binary_cross_entropy_with_logits(logits, target, reduction='none').mean((1,2,3))
    inter = (prob*target).sum((1,2,3))
    dice = 1-(2*inter+1e-6)/(prob.sum((1,2,3))+target.sum((1,2,3))+1e-6)
    overlap, box, _ = soft_box_giou_loss(logits, gt_boxes, roi_boxes, tau=tau, expand_scale=expand_scale)
    cs = compute_box_center_size_l1(box, gt_boxes)
    distill = ((logits.clamp(-10,10)-teacher.detach().float().clamp(-10,10)).square()
               * (.01*target+1-target)).mean((1,2,3))
    margin = F.relu(diag['bg_energy_vec'].float()-diag['roi_energy_vec'].float()+.05)
    gain = torch.zeros_like(overlap)
    if epoch >= gate_warmup_epochs:
        if off_logits is None:
            raise ValueError('ROI-off logits are required after gate warm-up')
        with torch.no_grad():
            off_error, _, _ = soft_box_giou_loss(off_logits.detach(), gt_boxes, roi_boxes, tau=tau, expand_scale=expand_scale)
            pi = ((off_error-overlap.detach())/.01).sigmoid()
            floor = float(diag['sample_gate_min'])
            raw_target = ((pi-floor)/(1-floor)).clamp(1e-4, 1-1e-4)
        gain = F.binary_cross_entropy_with_logits(diag['roi_sample_gate_logit_vec'].float(), raw_target, reduction='none')
    weights = {'HSI-VIS': .005, 'HSI-NIR': .05, 'HSI-RedNIR': .005}
    lt, lb = pix+dice, overlap+lambda_cs*cs
    la = (.05*gain if epoch >= gate_warmup_epochs else 0.) + weights[domain]*margin + .1*distill
    terms = dict(total=(lt+lb+la).mean(), L_T=lt.mean(), L_B=lb.mean(), L_A=la.mean(),
                 BCE=pix.mean(), Dice=dice.mean(), GIoU=overlap.mean(), center_size=cs.mean(),
                 gate_gain=gain.mean(), roi_margin=margin.mean(), distill=distill.mean())
    return terms['total'], terms
