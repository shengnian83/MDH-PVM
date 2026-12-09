"""Causal Robust Mask-to-Box state and component scoring."""
import math
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class RMBOptions:
    enable_robust_box: bool = True
    accept_score: float = 1.2
    lost_patience: int = 3
    recovery_expand: float = 2.0
    max_center_jump: float = 2.0
    max_area_ratio: float = 4.0
    min_area_ratio: float = 0.15
    mask_thresholds: str = '0.35,0.45,0.50,0.60'
    whole_cc_area_ratio: float = 2.5
    whole_pred_jump: float = 1.5
    robust_expand: float = 1.05
    pred_expand: float = 1.1


def compute_iou_xywh(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0] + b1[2], b2[0] + b2[2])
    y2 = min(b1[1] + b1[3], b2[1] + b2[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = b1[2] * b1[3] + b2[2] * b2[3] - inter

    return float(inter / (union + 1e-6))


def clamp_box_xywh(box, img_w, img_h, min_size=1.0):
    x = max(0.0, min(float(box[0]), float(img_w) - min_size))
    y = max(0.0, min(float(box[1]), float(img_h) - min_size))

    w = max(min_size, float(box[2]))
    h = max(min_size, float(box[3]))

    x = min(x, float(img_w) - min_size)
    y = min(y, float(img_h) - min_size)

    w = max(min_size, min(w, float(img_w) - x))
    h = max(min_size, min(h, float(img_h) - y))

    return [x, y, w, h]


def expand_box_xywh(box, scale, img_w, img_h):
    cx = box[0] + box[2] / 2.0
    cy = box[1] + box[3] / 2.0

    nw = box[2] * scale
    nh = box[3] * scale

    return clamp_box_xywh(
        [cx - nw / 2.0, cy - nh / 2.0, nw, nh],
        img_w,
        img_h,
    )


def extract_whole_mask_box(out_mask_logits, img_w, img_h):
    mask = (out_mask_logits[0] > 0.0).detach().cpu().numpy().squeeze()

    if mask.shape != (img_h, img_w):
        mask = cv2.resize(
            mask.astype(np.uint8),
            (img_w, img_h),
            interpolation=cv2.INTER_NEAREST,
        )

    ys, xs = np.where(mask > 0)

    if len(xs) > 0 and len(ys) > 0:
        box = [
            float(xs.min()),
            float(ys.min()),
            float(xs.max() - xs.min() + 1),
            float(ys.max() - ys.min() + 1),
        ]
        return clamp_box_xywh(box, img_w, img_h), True

    return None, False


def extract_cc_box(out_mask_logits, img_w, img_h):
    mask = (out_mask_logits[0] > 0.0).detach().cpu().numpy().squeeze()

    if mask.shape != (img_h, img_w):
        mask = cv2.resize(
            mask.astype(np.uint8),
            (img_w, img_h),
            interpolation=cv2.INTER_NEAREST,
        )

    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )

    if num > 1:
        best_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        clean = (labels == best_idx).astype(np.uint8)

        ys, xs = np.where(clean > 0)

        if len(xs) > 0 and len(ys) > 0:
            box = [
                float(xs.min()),
                float(ys.min()),
                float(xs.max() - xs.min() + 1),
                float(ys.max() - ys.min() + 1),
            ]
            return clamp_box_xywh(box, img_w, img_h), True

    return None, False


class TrackState:
    def __init__(self, init_box, img_w, img_h):
        self.last_box = list(init_box)
        self.last_safe_box = list(init_box)

        self.velocity = [0.0, 0.0]

        self.area_ema = max(1.0, init_box[2] * init_box[3])
        self.aspect_ema = init_box[2] / init_box[3] if init_box[3] > 0 else 1.0

        self.lost_count = 0
        self.img_w = img_w
        self.img_h = img_h

    def predict_box(self, patience, expand=2.0):
        if self.lost_count < patience:
            pred = [
                self.last_box[0] + self.velocity[0],
                self.last_box[1] + self.velocity[1],
                self.last_box[2],
                self.last_box[3],
            ]

            return clamp_box_xywh(
                pred,
                self.img_w,
                self.img_h,
            )

        return expand_box_xywh(
            self.last_safe_box,
            expand,
            self.img_w,
            self.img_h,
        )

    def update(self, box, is_safe=True):
        box = clamp_box_xywh(
            box,
            self.img_w,
            self.img_h,
        )

        cx_old = self.last_box[0] + self.last_box[2] / 2.0
        cy_old = self.last_box[1] + self.last_box[3] / 2.0

        cx_new = box[0] + box[2] / 2.0
        cy_new = box[1] + box[3] / 2.0

        if is_safe:
            self.velocity[0] = 0.5 * self.velocity[0] + 0.5 * (cx_new - cx_old)
            self.velocity[1] = 0.5 * self.velocity[1] + 0.5 * (cy_new - cy_old)

            self.last_safe_box = list(box)
            self.lost_count = 0

            self.area_ema = 0.8 * self.area_ema + 0.2 * max(1.0, box[2] * box[3])
            self.aspect_ema = 0.8 * self.aspect_ema + 0.2 * (
                box[2] / box[3] if box[3] > 0 else 1.0
            )
        else:
            self.lost_count += 1
            self.velocity[0] *= 0.5
            self.velocity[1] *= 0.5

        self.last_box = list(box)


def robust_propose_box(prob_map, state, args):
    pred_box = state.predict_box(
        args.lost_patience,
        args.recovery_expand,
    )

    candidates = []

    thresholds = [float(x) for x in args.mask_thresholds.split(",")]

    for thr in thresholds:
        bin_mask = (prob_map > thr).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            bin_mask,
            connectivity=8,
        )

        for i in range(1, num_labels):
            x, y, w, h, pixel_area = stats[i]

            if pixel_area < 10:
                continue

            box = clamp_box_xywh(
                [float(x), float(y), float(w), float(h)],
                state.img_w,
                state.img_h,
            )

            comp = prob_map[labels == i]
            mask_mean = float(comp.mean()) if comp.size > 0 else 0.0

            iou = compute_iou_xywh(
                box,
                pred_box,
            )

            cx = box[0] + box[2] / 2.0
            cy = box[1] + box[3] / 2.0

            pcx = pred_box[0] + pred_box[2] / 2.0
            pcy = pred_box[1] + pred_box[3] / 2.0

            dist = math.sqrt((cx - pcx) ** 2 + (cy - pcy) ** 2)
            dist_norm = dist / max(math.sqrt(state.area_ema), 1.0)

            area_ratio = (box[2] * box[3]) / max(state.area_ema, 1.0)

            cur_aspect = box[2] / max(box[3], 1e-6)
            aspect_ratio = cur_aspect / max(state.aspect_ema, 1e-6)

            if (
                dist > args.max_center_jump * math.sqrt(max(state.area_ema, 1.0))
                and mask_mean < 0.65
            ):
                continue

            if area_ratio > args.max_area_ratio or area_ratio < args.min_area_ratio:
                continue

            score = (
                1.0 * mask_mean
                + 1.5 * iou
                - 0.8 * dist_norm
                - 0.5 * abs(math.log(max(area_ratio, 1e-5)))
                - 0.3 * abs(math.log(max(aspect_ratio, 1e-5)))
            )

            candidates.append((score, box))

    diag = {
        "mode": "no_candidate",
        "score": 0.0,
        "num_cands": len(candidates),
        "lost_cnt": state.lost_count,
    }

    if not candidates:
        return pred_box, diag

    candidates.sort(key=lambda x: x[0], reverse=True)

    best_score, best_box = candidates[0]

    diag["score"] = float(best_score)
    diag["mode"] = "direct" if best_score >= args.accept_score else "smooth"

    return best_box, diag




def select_box(out_mask_logits, track_state, args):
    """Apply the supplied RMB acceptance hierarchy and update causal state."""
    import torch
    orig_w, orig_h = track_state.img_w, track_state.img_h
    whole_box, whole_ok = extract_whole_mask_box(out_mask_logits, orig_w, orig_h)
    cc_box, cc_ok = extract_cc_box(out_mask_logits, orig_w, orig_h)
    tracker_metrics = dict(total_cands=0, anomaly=0, whole_fallback=0,
                           robust_accept=0, cc_fallback=0, pred_fallback=0)
    if args.enable_robust_box:
        prob_map = torch.sigmoid(out_mask_logits[0]).detach().cpu().numpy().squeeze()

        if prob_map.shape != (orig_h, orig_w):
            prob_map = cv2.resize(
                prob_map,
                (orig_w, orig_h),
                interpolation=cv2.INTER_LINEAR,
            )

        robust_box, diag_info = robust_propose_box(
            prob_map,
            track_state,
            args,
        )

        tracker_metrics["total_cands"] += diag_info["num_cands"]

        whole_is_anomaly = False

        if whole_ok and cc_ok:
            w_area = whole_box[2] * whole_box[3]
            c_area = cc_box[2] * cc_box[3]

            pred_box = track_state.predict_box(
                args.lost_patience,
                args.recovery_expand,
            )

            wx = whole_box[0] + whole_box[2] / 2.0
            wy = whole_box[1] + whole_box[3] / 2.0

            px = pred_box[0] + pred_box[2] / 2.0
            py = pred_box[1] + pred_box[3] / 2.0

            center_dist = math.sqrt((wx - px) ** 2 + (wy - py) ** 2)
            norm = math.sqrt(max(track_state.area_ema, 1.0))
            area_ratio = w_area / max(c_area, 1.0)

            if (
                area_ratio > args.whole_cc_area_ratio
                and center_dist > args.whole_pred_jump * norm
            ):
                whole_is_anomaly = True
                tracker_metrics["anomaly"] += 1

        accept_robust = (
            diag_info["mode"] == "direct"
            and diag_info["score"] >= args.accept_score
            and whole_is_anomaly
        )

        if whole_ok and not whole_is_anomaly:
            pbox = whole_box
            track_state.update(pbox, is_safe=True)
            tracker_metrics["whole_fallback"] += 1

        elif whole_is_anomaly:
            if accept_robust:
                pbox = expand_box_xywh(
                    robust_box,
                    args.robust_expand,
                    orig_w,
                    orig_h,
                )
                track_state.update(pbox, is_safe=True)
                tracker_metrics["robust_accept"] += 1

            elif cc_ok:
                pbox = expand_box_xywh(
                    cc_box,
                    args.robust_expand,
                    orig_w,
                    orig_h,
                )
                track_state.update(pbox, is_safe=True)
                tracker_metrics["cc_fallback"] += 1

            elif whole_ok:
                pbox = whole_box
                track_state.update(pbox, is_safe=True)
                tracker_metrics["whole_fallback"] += 1

            else:
                pbox = track_state.predict_box(
                    args.lost_patience,
                    args.recovery_expand,
                )
                pbox = expand_box_xywh(
                    pbox,
                    args.pred_expand,
                    orig_w,
                    orig_h,
                )
                track_state.update(pbox, is_safe=False)
                tracker_metrics["pred_fallback"] += 1

        elif not whole_ok and cc_ok:
            pbox = expand_box_xywh(
                cc_box,
                args.robust_expand,
                orig_w,
                orig_h,
            )
            track_state.update(pbox, is_safe=True)
            tracker_metrics["cc_fallback"] += 1

        else:
            pbox = track_state.predict_box(
                args.lost_patience,
                args.recovery_expand,
            )
            pbox = expand_box_xywh(
                pbox,
                args.pred_expand,
                orig_w,
                orig_h,
            )
            track_state.update(pbox, is_safe=False)
            tracker_metrics["pred_fallback"] += 1
    else:
        if whole_ok:
            pbox = whole_box
            track_state.update(pbox, is_safe=True)
        else:
            pbox = track_state.predict_box(
                args.lost_patience,
                args.recovery_expand,
            )
            track_state.update(pbox, is_safe=False)

    return pbox, tracker_metrics
