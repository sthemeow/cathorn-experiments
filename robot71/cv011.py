"""CV-011 (`GlassFree-Stream`) Standalone CPU Estimator Module (M4 & M5).

Zero-CAD, pure-CPU (`numpy` + `cv2`, Python 3.11) stereo perception module for upright
transparent laboratory glassware during closed-loop robotic approach (`~0.8 m -> 0.25 m`).

Public API:
    estimate(
        left_rgb, right_rgb, K, B_mm, P_world_mm, R_world_from_cam,
        state, mask_L, mask_R, mode="M5"
    ) -> (out, state)

Coordinate & Camera Conventions:
    - World frame has +Z pointing UP; vessels are assumed upright (symmetry axis = [0, 0, 1]).
    - No CAD models, vessel IDs, table height, or ground truth are used.
    - `P_world_mm` is the midpoint of the left and right camera optical centers in world mm.
    - `R_world_from_cam` (3x3) has columns `[right, down, forward]` in world coordinates.
      Optical centers are `P_L = P_world_mm - 0.5 * B_mm * right` and
      `P_R = P_world_mm + 0.5 * B_mm * right` (strictly parallel stereo baseline).
    - `K` uses pixel-center convention: integer index `(col, row) = (u, v)` is the pixel center
      (e.g. `cx = (W - 1) / 2 = 639.5`, `cy = (H - 1) / 2 = 383.5` for `1280x768`).
    - Supports arbitrary camera roll (e.g. +-5 deg and beyond), downward pitch 0..35 deg,
      and partial border clipping near close range (~0.25 m).

Modes:
    - `"M4"`: Stateless single-frame analytical stereo estimator.
    - `"M5"`: Stateful multi-frame SRIF / Precision-Weighted Information Filter with
              border-clipping isolation and exact ray re-triangulation of earlier unclipped
              top/bottom observations against refined close-range `(x_c, y_c)`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


_RING_PHIS_32 = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
_RING_COS_32 = np.cos(_RING_PHIS_32)
_RING_SIN_32 = np.sin(_RING_PHIS_32)

_RING_PHIS_36 = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
_RING_RAD_36 = np.column_stack([np.cos(_RING_PHIS_36), np.sin(_RING_PHIS_36), np.zeros(36, dtype=np.float64)])
_RING_PHIS_28 = np.linspace(0.0, 2.0 * np.pi, 28, endpoint=False)
_RING_RAD_28 = np.column_stack([np.cos(_RING_PHIS_28), np.sin(_RING_PHIS_28), np.zeros(28, dtype=np.float64)])

_NOM_UP_W = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _tukey_weights(r: np.ndarray, c: float) -> np.ndarray:
    w = np.zeros_like(r, dtype=np.float64)
    if c <= 1e-12:
        return np.ones_like(r, dtype=np.float64)
    m = np.abs(r) < c
    u = r[m] / c
    w[m] = (1.0 - u * u) ** 2
    return w


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    vals = np.asarray(values, dtype=np.float64)
    ws = np.asarray(weights, dtype=np.float64)
    if len(vals) == 0:
        return 0.0
    if len(vals) == 1 or float(ws.sum()) <= 1e-12:
        return float(np.median(vals))
    order = np.argsort(vals)
    vals_s = vals[order]
    ws_s = ws[order]
    cdf = np.cumsum(ws_s) / float(ws_s.sum())
    idx = min(int(np.searchsorted(cdf, 0.5)), len(vals_s) - 1)
    return float(vals_s[idx])


def _smooth_1d(arr: np.ndarray, sigma: float = 1.3) -> np.ndarray:
    if len(arr) < 5:
        return arr.astype(np.float64, copy=True)
    k = max(3, int(round(sigma * 4.0)) | 1)
    k = min(k, len(arr) if (len(arr) % 2 == 1) else max(3, len(arr) - 1))
    xs = np.arange(-(k // 2), k // 2 + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (xs / max(sigma, 0.5)) ** 2)
    kern /= kern.sum()
    pad = k // 2
    padded = np.pad(arr.astype(np.float64), (pad, pad), mode="edge")
    return np.convolve(padded, kern, mode="valid")


@dataclass(frozen=True)
class _StereoCam:
    fx: float
    fy: float
    cx: float
    cy: float
    R_c_w: np.ndarray  # (3, 3) world -> cam: X_c = R_c_w @ (X_w - C_w)
    C_w: np.ndarray    # (3,) optical center in world metres

    def project(self, X_w: np.ndarray) -> np.ndarray:
        Xc = (X_w - self.C_w[None, :]) @ self.R_c_w.T
        z = np.maximum(Xc[:, 2], 1e-6)
        return np.column_stack([
            self.cx + self.fx * Xc[:, 0] / z,
            self.cy + self.fy * Xc[:, 1] / z,
        ])


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    """Keep the main vessel component plus any vertically aligned secondary parts (e.g. narrow
    neck/rim briefly disconnected by segmentation), discarding tiny isolated specks.
    Runs strictly on the tight non-empty bounding box for fast CPU execution."""
    m_bool = np.asarray(mask, dtype=bool)
    rows_any = m_bool.any(axis=1)
    if not rows_any.any():
        return m_bool
    cols_any = m_bool.any(axis=0)
    r0 = int(np.argmax(rows_any))
    r1 = len(rows_any) - int(np.argmax(rows_any[::-1]))
    c0 = int(np.argmax(cols_any))
    c1 = len(cols_any) - int(np.argmax(cols_any[::-1]))

    sub_u8 = m_bool[r0:r1, c0:c1].astype(np.uint8)
    if int(sub_u8.sum()) < 40:
        return m_bool
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(sub_u8, connectivity=8)
    if num_labels <= 2:
        return m_bool

    areas = stats[1:, cv2.CC_STAT_AREA]
    main_idx = int(np.argmax(areas)) + 1
    main_area = int(stats[main_idx, cv2.CC_STAT_AREA])
    mx0 = int(stats[main_idx, cv2.CC_STAT_LEFT])
    mw = int(stats[main_idx, cv2.CC_STAT_WIDTH])
    mx1 = mx0 + mw
    corridor_lo = mx0 - max(12.0, 0.35 * mw)
    corridor_hi = mx1 + max(12.0, 0.35 * mw)
    min_keep_area = max(30, int(0.02 * main_area))

    sub_keep = labels == main_idx
    for lbl in range(1, num_labels):
        if lbl == main_idx:
            continue
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_keep_area:
            continue
        lx0 = int(stats[lbl, cv2.CC_STAT_LEFT])
        lw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        lcx = lx0 + 0.5 * lw
        if corridor_lo <= lcx <= corridor_hi:
            sub_keep |= labels == lbl

    out = np.zeros_like(m_bool)
    out[r0:r1, c0:c1] = sub_keep
    return out


def _bilinear_feat(feat: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Vectorized multi-channel bilinear sampling (pixel-center convention: (x, y) is pixel center)."""
    h, w = feat.shape[:2]
    x = xy[:, 0]
    y = xy[:, 1]
    ok = (x >= 0.0) & (x <= w - 1.001) & (y >= 0.0) & (y <= h - 1.001)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx = (x - x0).astype(np.float32)[:, None]
    fy = (y - y0).astype(np.float32)[:, None]
    w00 = (1.0 - fx) * (1.0 - fy)
    w01 = fx * (1.0 - fy)
    w10 = (1.0 - fx) * fy
    w11 = fx * fy
    val = (
        feat[y0, x0] * w00
        + feat[y0, x0 + 1] * w01
        + feat[y0 + 1, x0] * w10
        + feat[y0 + 1, x0 + 1] * w11
    )
    return val * ok[:, None]


def _fast_roi_gradients(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    border_px: int = 2,
    pad: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]] | None:
    """Compute Gaussian-smoothed Sobel gradients, packed feature tensor, and border-aware SDF
    strictly inside the tight mask ROI."""
    rows_any = mask.any(axis=1)
    if not rows_any.any():
        return None
    cols_any = mask.any(axis=0)
    H, W = mask.shape
    y_min = int(np.argmax(rows_any))
    y_max = H - 1 - int(np.argmax(rows_any[::-1]))
    x_min = int(np.argmax(cols_any))
    x_max = W - 1 - int(np.argmax(cols_any[::-1]))

    x0 = max(0, x_min - pad)
    x1 = min(W, x_max + pad + 1)
    y0 = max(0, y_min - pad)
    y1 = min(H, y_max + pad + 1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return None

    sub = img_rgb[y0:y1, x0:x1]
    if sub.ndim == 2:
        sub = np.repeat(sub[..., None], 3, axis=2)
    sub_f = sub.astype(np.float32)
    m_sub = mask[y0:y1, x0:x1].astype(np.uint8) * 255

    g_blur = cv2.GaussianBlur(sub_f, (5, 5), 1.15)
    gx_rgb = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_rgb = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    mag = np.sqrt((gx_rgb * gx_rgb + gy_rgb * gy_rgb).sum(axis=2)) + 1e-6
    gx_1 = np.sqrt((gx_rgb * gx_rgb).sum(axis=2))

    # Border-aware SDF: preserve foreground continuity across clipped frame edges
    h_roi, w_roi = m_sub.shape
    m_pad = np.zeros((h_roi + 2, w_roi + 2), dtype=np.uint8)
    m_pad[1:-1, 1:-1] = m_sub
    if y0 == 0:
        m_pad[0, 1:-1] = m_sub[0, :]
    if y1 == H:
        m_pad[-1, 1:-1] = m_sub[-1, :]
    if x0 == 0:
        m_pad[1:-1, 0] = m_sub[:, 0]
    if x1 == W:
        m_pad[1:-1, -1] = m_sub[:, -1]

    d_in = cv2.distanceTransform(m_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    d_out = cv2.distanceTransform(255 - m_pad, cv2.DIST_L2, 3)[1:-1, 1:-1]
    sdf = d_in - d_out

    ext_gate = np.where(sdf < -1.5, np.exp(-0.5 * ((sdf + 1.5) / 1.4) ** 2), 1.0).astype(np.float32)
    limb_gate = np.where(sdf > 18.0, np.exp(-0.5 * ((sdf - 18.0) / 6.0) ** 2), ext_gate).astype(np.float32)
    gx_1 *= limb_gate
    gx_rgb *= ext_gate[..., None]
    gy_rgb *= ext_gate[..., None]

    # Zero out gradients right along clipped image boundaries
    if y0 == 0:
        b = min(border_px + 1, h_roi)
        gx_1[:b, :] = 0.0
        gx_rgb[:b, :] = 0.0
        gy_rgb[:b, :] = 0.0
    if y1 == H:
        b = min(border_px + 1, h_roi)
        gx_1[h_roi - b :, :] = 0.0
        gx_rgb[h_roi - b :, :] = 0.0
        gy_rgb[h_roi - b :, :] = 0.0
    if x0 == 0:
        b = min(border_px + 1, w_roi)
        gx_1[:, :b] = 0.0
        gx_rgb[:, :b] = 0.0
        gy_rgb[:, :b] = 0.0
    if x1 == W:
        b = min(border_px + 1, w_roi)
        gx_1[:, w_roi - b :] = 0.0
        gx_rgb[:, w_roi - b :] = 0.0
        gy_rgb[:, w_roi - b :] = 0.0

    # Pack [gx_rgb(3), gy_rgb(3), mag(1), sdf(1)] into a single contiguous (H, W, 8) float32 tensor
    feat8 = np.empty((h_roi, w_roi, 8), dtype=np.float32)
    feat8[:, :, 0:3] = gx_rgb
    feat8[:, :, 3:6] = gy_rgb
    feat8[:, :, 6] = mag
    feat8[:, :, 7] = sdf

    return gx_1, gy_rgb, mag, feat8, sdf, (x0, y0, x1, y1)


def _extract_subpixel_stereo_limbs(
    img_L: np.ndarray,
    img_R: np.ndarray,
    mask_L: np.ndarray,
    mask_R: np.ndarray,
    d_min: float,
    border_px: int = 2,
) -> dict[str, Any] | None:
    """Extract sub-pixel left/right grazing limbs across epipolar scanlines with border-clipping
    exclusion and exact pixel-center continuous mask fallback."""
    gL = _fast_roi_gradients(img_L, mask_L, border_px=border_px)
    gR = _fast_roi_gradients(img_R, mask_R, border_px=border_px)
    if gL is None or gR is None:
        return None
    gxL, _, magL, _, _, (x0L, y0L, _, _) = gL
    gxR, _, magR, _, _, (x0R, y0R, _, _) = gR

    H, W = mask_L.shape
    rows_L_any = mask_L.any(axis=1)
    rows_R_any = mask_R.any(axis=1)
    if int(rows_L_any.sum()) < 12 or int(rows_R_any.sum()) < 12:
        return None

    yL_min = int(np.argmax(rows_L_any))
    yL_max = H - 1 - int(np.argmax(rows_L_any[::-1]))
    yR_min = int(np.argmax(rows_R_any))
    yR_max = H - 1 - int(np.argmax(rows_R_any[::-1]))

    top_clip_L = bool(mask_L[: border_px + 1, :].any())
    top_clip_R = bool(mask_R[: border_px + 1, :].any())
    bot_clip_L = bool(mask_L[H - border_px - 1 :, :].any())
    bot_clip_R = bool(mask_R[H - border_px - 1 :, :].any())
    left_clip_L = bool(mask_L[:, : border_px + 1].any())
    left_clip_R = bool(mask_R[:, : border_px + 1].any())
    right_clip_L = bool(mask_L[:, W - border_px - 1 :].any())
    right_clip_R = bool(mask_R[:, W - border_px - 1 :].any())

    top_clipped = top_clip_L or top_clip_R
    bot_clipped = bot_clip_L or bot_clip_R
    left_clipped = left_clip_L or left_clip_R
    right_clipped = right_clip_L or right_clip_R

    y_top_ov = max(yL_min, yR_min)
    y_bot_ov = min(yL_max, yR_max)
    span = y_bot_ov - y_top_ov
    if span < 12:
        return None

    y_start = (y_top_ov + border_px + 2) if top_clipped else (y_top_ov + max(2, int(round(0.065 * span))))
    y_end = (y_bot_ov - border_px - 2) if bot_clipped else (y_bot_ov - max(2, int(round(0.055 * span))))
    if y_end <= y_start + 4:
        y_start = y_top_ov + 1
        y_end = y_bot_ov - 1
    if y_end <= y_start:
        return None

    step_y = max(1, int(round((y_end - y_start) / 60.0)))
    scan_ys = np.arange(y_start, y_end + 1, step_y, dtype=np.int32)

    # Vectorized per-scanline left/right mask bounds (eliminates per-row np.nonzero calls)
    subL = mask_L[scan_ys]
    subR = mask_R[scan_ys]
    cntL = subL.sum(axis=1)
    cntR = subR.sum(axis=1)
    valid_row = (cntL >= 4) & (cntR >= 4)
    scan_ys = scan_ys[valid_row]
    if len(scan_ys) == 0:
        return None
    subL = subL[valid_row]
    subR = subR[valid_row]
    xL0_arr = np.argmax(subL, axis=1)
    xL1_arr = W - 1 - np.argmax(subL[:, ::-1], axis=1)
    xR0_arr = np.argmax(subR, axis=1)
    xR1_arr = W - 1 - np.argmax(subR[:, ::-1], axis=1)

    def refine_border_1d(
        gx_roi: np.ndarray,
        mag_roi: np.ndarray,
        rx0: int,
        ry0: int,
        y_full: int,
        x_init: int,
        row_w: int,
        is_right: bool,
    ) -> tuple[float, bool]:
        u_mask = float(x_init) + (0.5 if is_right else -0.5)
        yl = y_full - ry0
        if yl < 1 or yl >= gx_roi.shape[0] - 1:
            return u_mask, False
        xl_c = x_init - rx0
        out_pad = min(3, max(1, int(round(0.15 * row_w))))
        in_pad = min(6, max(2, int(round(0.28 * row_w))))
        if is_right:
            lo = max(1, xl_c - in_pad)
            hi = min(gx_roi.shape[1] - 2, xl_c + out_pad)
        else:
            lo = max(1, xl_c - out_pad)
            hi = min(gx_roi.shape[1] - 2, xl_c + in_pad)
        if hi <= lo + 1:
            return u_mask, False

        gx_seg = gx_roi[yl, lo : hi + 1]
        mg_seg = mag_roi[yl, lo : hi + 1]
        coh = np.clip(gx_seg / (mg_seg + 1e-5), 0.0, 1.0)
        score = gx_seg * (coh * coh)
        s_max = float(score.max())
        if s_max < 2.5:
            return u_mask, False

        if len(score) >= 3:
            mid = score[1:-1]
            pks = np.nonzero((mid >= score[:-2]) & (mid >= score[2:]) & (mid >= 0.38 * s_max))[0] + 1
            if len(pks) == 0:
                pk = int(np.argmax(score))
            else:
                pk = int(pks[-1] if is_right else pks[0])
        else:
            pk = int(np.argmax(score))

        sub = 0.0
        if 0 < pk < len(score) - 1:
            a, b, c = float(score[pk - 1]), float(score[pk]), float(score[pk + 1])
            denom = a - 2.0 * b + c
            if abs(denom) > 1e-6:
                sub = float(np.clip(0.5 * (a - c) / denom, -0.65, 0.65))
        u_rgb = float(rx0 + lo + pk) + sub
        max_dev = max(4.5, 0.28 * row_w)
        if abs(u_rgb - u_mask) > max_dev:
            return u_mask, False
        return u_rgb, True

    rows_both = []
    rows_left = []
    rows_right = []
    rgb_locks = 0
    rgb_total = 0

    for i in range(len(scan_ys)):
        y = int(scan_ys[i])
        xL0_i = int(xL0_arr[i])
        xL1_i = int(xL1_arr[i])
        xR0_i = int(xR0_arr[i])
        xR1_i = int(xR1_arr[i])
        row_w = min(xL1_i - xL0_i + 1, xR1_i - xR0_i + 1)

        clip_l = (xL0_i <= border_px) or (xR0_i <= border_px)
        clip_r = (xL1_i >= W - 1 - border_px) or (xR1_i >= W - 1 - border_px)

        uL0 = uR0 = uL1 = uR1 = None
        if not clip_l:
            uL0, lk0 = refine_border_1d(gxL, magL, x0L, y0L, y, xL0_i, row_w, is_right=False)
            uR0, rk0 = refine_border_1d(gxR, magR, x0R, y0R, y, xR0_i, row_w, is_right=False)
            rgb_locks += int(lk0) + int(rk0)
            rgb_total += 2
        if not clip_r:
            uL1, lk1 = refine_border_1d(gxL, magL, x0L, y0L, y, xL1_i, row_w, is_right=True)
            uR1, rk1 = refine_border_1d(gxR, magR, x0R, y0R, y, xR1_i, row_w, is_right=True)
            rgb_locks += int(lk1) + int(rk1)
            rgb_total += 2

        yf = float(y)
        if uL0 is not None and uR0 is not None and (uL0 - uR0) > d_min:
            rows_left.append((yf, uL0, uR0))
        if uL1 is not None and uR1 is not None and (uL1 - uR1) > d_min:
            rows_right.append((yf, uL1, uR1))
        if uL0 is not None and uR0 is not None and uL1 is not None and uR1 is not None:
            wL = uL1 - uL0
            wR = uR1 - uR0
            disp_m = 0.5 * (uL0 + uL1) - 0.5 * (uR0 + uR1)
            w_tol = max(4.0, 0.16 * min(wL, wR))
            if wL > 5.0 and wR > 5.0 and disp_m > d_min and abs(wL - wR) <= w_tol:
                rows_both.append((yf, uL0, uL1, uR0, uR1))

    # Vectorized robust top/bottom mask crest (pixel-center continuous boundary: y_min - 0.5, y_max + 0.5)
    cols_L_any = mask_L.any(axis=0)
    xL_min_all = int(np.argmax(cols_L_any))
    xL_max_all = W - 1 - int(np.argmax(cols_L_any[::-1]))
    if len(rows_both) >= 2:
        xc_top = 0.5 * (rows_both[0][1] + rows_both[0][2])
        hw_top = max(3.0, 0.20 * 0.5 * (rows_both[0][2] - rows_both[0][1]))
        xc_bot = 0.5 * (rows_both[-1][1] + rows_both[-1][2])
        hw_bot = max(3.0, 0.20 * 0.5 * (rows_both[-1][2] - rows_both[-1][1]))
    else:
        xc_top = xc_bot = 0.5 * float(xL_min_all + xL_max_all)
        hw_top = hw_bot = max(3.0, 0.15 * float(xL_max_all - xL_min_all))

    c_t0 = max(0, int(round(xc_top - hw_top)))
    c_t1 = min(W, int(round(xc_top + hw_top)) + 1)
    band_t = mask_L[yL_min : yL_max + 1, c_t0:c_t1]
    col_ok_t = band_t.any(axis=0)
    if col_ok_t.any():
        col_ymins = yL_min + np.argmax(band_t[:, col_ok_t], axis=0)
        y_top_robust = float(np.percentile(col_ymins, 25)) - 0.5
    else:
        y_top_robust = float(yL_min) - 0.5

    c_b0 = max(0, int(round(xc_bot - hw_bot)))
    c_b1 = min(W, int(round(xc_bot + hw_bot)) + 1)
    band_b = mask_L[yL_min : yL_max + 1, c_b0:c_b1]
    col_ok_b = band_b.any(axis=0)
    if col_ok_b.any():
        col_ymaxs = yL_max - np.argmax(band_b[::-1, col_ok_b], axis=0)
        y_bot_robust = float(np.percentile(col_ymaxs, 75)) + 0.5
    else:
        y_bot_robust = float(yL_max) + 0.5

    hw_top_direct_px = None
    if not top_clipped:
        y_pt = int(np.clip(round(y_top_robust + max(4.0, 0.045 * span)), 0, H - 1))
        row_t = mask_L[y_pt]
        if int(row_t.sum()) >= 4:
            x0t = int(np.argmax(row_t))
            x1t = W - 1 - int(np.argmax(row_t[::-1]))
            if x0t > border_px and x1t < W - 1 - border_px:
                hw_top_direct_px = 0.5 * float(x1t - x0t + 1)

    hw_bot_direct_px = None
    if not bot_clipped:
        y_pb = int(np.clip(round(y_bot_robust - max(4.0, 0.035 * span)), 0, H - 1))
        row_b = mask_L[y_pb]
        if int(row_b.sum()) >= 4:
            x0b = int(np.argmax(row_b))
            x1b = W - 1 - int(np.argmax(row_b[::-1]))
            if x0b > border_px and x1b < W - 1 - border_px:
                hw_bot_direct_px = 0.5 * float(x1b - x0b + 1)

    epipolar_dy_px = 0.0
    if not top_clipped:
        epipolar_dy_px = max(epipolar_dy_px, abs(float(yL_min) - float(yR_min)))
    if not bot_clipped:
        epipolar_dy_px = max(epipolar_dy_px, abs(float(yL_max) - float(yR_max)))

    return {
        "gL": gL,
        "gR": gR,
        "y_top_mask": y_top_robust,
        "y_bot_mask": y_bot_robust,
        "hw_top_direct_px": hw_top_direct_px,
        "hw_bot_direct_px": hw_bot_direct_px,
        "epipolar_dy_px": epipolar_dy_px,
        "rgb_locked_frac": float(rgb_locks / max(rgb_total, 1)),
        "clipped": {
            "top": top_clipped,
            "bottom": bot_clipped,
            "left": left_clipped,
            "right": right_clipped,
        },
        "rows_both": np.array(rows_both, dtype=np.float64) if rows_both else np.zeros((0, 5), dtype=np.float64),
        "rows_left": np.array(rows_left, dtype=np.float64) if rows_left else np.zeros((0, 3), dtype=np.float64),
        "rows_right": np.array(rows_right, dtype=np.float64) if rows_right else np.zeros((0, 3), dtype=np.float64),
    }


def _retriangulate_ring_z(
    cam_L: _StereoCam,
    xy_w: np.ndarray,
    r_m: float,
    y_target: float,
    z_init: float,
    is_bottom: bool,
) -> float:
    """Fast 3-step secant refinement for world z of a horizontal circle touching image row y_target."""
    dx = r_m * _RING_COS_32
    dy = r_m * _RING_SIN_32
    pts = np.empty((32, 3), dtype=np.float64)
    pts[:, 0] = xy_w[0] + dx
    pts[:, 1] = xy_w[1] + dy

    def y_ext_at(z_val: float) -> float:
        pts[:, 2] = z_val
        Xc = (pts - cam_L.C_w[None, :]) @ cam_L.R_c_w.T
        v = cam_L.cy + cam_L.fy * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-6)
        return float(v.max() if is_bottom else v.min())

    z0 = float(z_init)
    f0 = y_ext_at(z0) - y_target
    z1 = z0 + 0.004
    f1 = y_ext_at(z1) - y_target
    for _ in range(3):
        if abs(f1 - f0) < 1e-7:
            break
        dz = float(np.clip(-f1 * (z1 - z0) / (f1 - f0), -0.04, 0.04))
        z2 = z1 + dz
        f2 = y_ext_at(z2) - y_target
        z0, f0 = z1, f1
        z1, f1 = z2, f2
        if abs(f1) < 1e-4:
            break
    return float(np.clip(z1, z_init - 0.14, z_init + 0.14))


def _solve_circle_ext_z_batch(
    cam_L: _StereoCam,
    xy_w: np.ndarray,
    r_cands_m: np.ndarray,
    y_target: float,
    z_lo: float,
    z_hi: float,
    is_bottom: bool,
) -> np.ndarray:
    """Vectorized batch solve of z0(r_k) across all candidate radii simultaneously."""
    R_n = len(r_cands_m)
    S_n = 41
    z_probe = np.linspace(z_lo, z_hi, S_n)
    # Shape: (R_n, S_n, 32, 3) -> single vectorized matrix multiply
    pts = np.empty((R_n, S_n, 32, 3), dtype=np.float64)
    pts[:, :, :, 0] = xy_w[0] + r_cands_m[:, None, None] * _RING_COS_32[None, None, :]
    pts[:, :, :, 1] = xy_w[1] + r_cands_m[:, None, None] * _RING_SIN_32[None, None, :]
    pts[:, :, :, 2] = z_probe[None, :, None]

    Xc = (pts.reshape(-1, 3) - cam_L.C_w[None, :]) @ cam_L.R_c_w.T
    v = (cam_L.cy + cam_L.fy * Xc[:, 1] / np.maximum(Xc[:, 2], 1e-6)).reshape(R_n, S_n, 32)
    y_ext = v.max(axis=2) if is_bottom else v.min(axis=2)

    z0_arr = np.empty(R_n, dtype=np.float64)
    for ri in range(R_n):
        ye = y_ext[ri]
        if ye[0] <= ye[-1]:
            z_init = float(np.interp(y_target, ye, z_probe))
        else:
            z_init = float(np.interp(y_target, ye[::-1], z_probe[::-1]))
        z0_arr[ri] = _retriangulate_ring_z(cam_L, xy_w, float(r_cands_m[ri]), y_target, z_init, is_bottom=is_bottom)
    return z0_arr


def _localize_stereo_ring_2d(
    xy_w: np.ndarray,
    z_lo_probe: float,
    z_hi_probe: float,
    r_cands_m: np.ndarray,
    r_direct_m: float | None,
    y_target_L: float,
    ds_offsets_m: np.ndarray,
    slab_shift_m: float,
    cams: list[_StereoCam],
    grad_packs: list[tuple],
    is_bottom: bool,
) -> tuple[float, float, float, float]:
    """Fully vectorized 2D Stereo Visual-Hull + Sub-Pixel TIR Ring Solver (pixel-center convention,
    arbitrary roll/pitch). Evaluates all (r_cand, ds) in a single batched projection + bilinear pass.

    Returns:
        (z_opt_m, r_opt_m, peak_score, ds_opt_m) where `ds_opt_m = z_opt_m - z_s0(r_opt_m)`.
    """
    rad_dirs = _RING_RAD_28 if is_bottom else _RING_RAD_36
    n_az = rad_dirs.shape[0]

    z_mid = 0.5 * (z_lo_probe + z_hi_probe)
    v_cam0 = cams[0].C_w - np.array([xy_w[0], xy_w[1], z_mid], dtype=np.float64)
    v_cam0[2] = 0.0
    v_cam0 /= np.linalg.norm(v_cam0) + 1e-9
    rad_dot_cam = rad_dirs @ v_cam0
    fw_mask = rad_dot_cam > 0.22
    eq_mask = np.abs(rad_dot_cam) <= 0.42

    R_n = len(r_cands_m)
    D_n = len(ds_offsets_m)
    z0_per_r = _solve_circle_ext_z_batch(cams[0], xy_w, r_cands_m, y_target_L, z_lo_probe, z_hi_probe, is_bottom=is_bottom)

    # Build ALL (R_n, D_n, n_az, 3) ring points in one array
    z_grid = z0_per_r[:, None] + slab_shift_m + ds_offsets_m[None, :]  # (R_n, D_n)
    pts = np.empty((R_n, D_n, n_az, 3), dtype=np.float64)
    pts[:, :, :, 0] = xy_w[0] + r_cands_m[:, None, None] * rad_dirs[None, None, :, 0]
    pts[:, :, :, 1] = xy_w[1] + r_cands_m[:, None, None] * rad_dirs[None, None, :, 1]
    pts[:, :, :, 2] = z_grid[:, :, None]
    pts_flat = pts.reshape(-1, 3)

    pt_views = []
    hull_ok_frac = np.zeros((R_n, D_n), dtype=np.float64)

    for cam, (_, _, _, feat8, _, (rx0, ry0, _, _)) in zip(cams, grad_packs):
        uv = cam.project(pts_flat).reshape(R_n, D_n, n_az, 2)
        tan = np.roll(uv, -1, axis=2) - np.roll(uv, 1, axis=2)
        t_len = np.linalg.norm(tan, axis=3, keepdims=True)
        valid_tan = (t_len[..., 0] >= 1e-3).astype(np.float64)
        nu = np.stack([-tan[..., 1], tan[..., 0]], axis=3) / (t_len + 1e-9)

        # Single batched 8-channel bilinear lookup (pixel-center convention: NO -0.5 offset)
        xy_loc = uv.reshape(-1, 2) - np.array([[float(rx0), float(ry0)]], dtype=np.float64)
        sampled = _bilinear_feat(feat8, xy_loc).reshape(R_n, D_n, n_az, 8)
        gxs = sampled[..., 0:3]
        gys = sampled[..., 3:6]
        mgs = sampled[..., 6] + 1e-5
        sdfs = sampled[..., 7]

        d_str = np.linalg.norm(gxs * nu[..., 0:1] + gys * nu[..., 1:2], axis=3)
        coh = np.clip(d_str / mgs, 0.0, 1.0)
        pt_score = np.where(coh >= 0.85, d_str, d_str * (coh ** 4)) * valid_tan

        in_hull = (sdfs >= -4.5).astype(np.float64)
        on_eq = ((sdfs[:, :, eq_mask] >= -4.5) & (sdfs[:, :, eq_mask] <= 12.0)).astype(np.float64).mean(axis=2)
        pt_score = pt_score * np.where(sdfs >= -4.0, 1.0, np.exp(-0.5 * ((sdfs + 4.0) / 2.0) ** 2))
        if is_bottom:
            bot_band = np.where(sdfs <= 20.0, 1.0, np.exp(-0.5 * ((sdfs - 20.0) / 6.0) ** 2))
            pt_score = pt_score * bot_band
            if fw_mask.any():
                hull_ok_frac += 0.5 * (0.55 * in_hull[:, :, fw_mask].mean(axis=2) + 0.45 * on_eq)
            else:
                hull_ok_frac += 0.5 * (0.55 * in_hull.mean(axis=2) + 0.45 * on_eq)
        else:
            hull_ok_frac += 0.5 * (0.55 * in_hull.mean(axis=2) + 0.45 * on_eq)
        pt_views.append(pt_score)

    pt_coinc = 2.0 * np.sqrt(np.maximum(pt_views[0] * pt_views[1], 0.0))
    if is_bottom and fw_mask.any():
        tot_sc = pt_coinc[:, :, fw_mask].mean(axis=2)
    else:
        k_keep = max(8, int(0.68 * n_az))
        tot_sc = np.sort(pt_coinc, axis=2)[:, :, -k_keep:].mean(axis=2)

    ds_prior = np.exp(-0.5 * (ds_offsets_m / 0.0085) ** 2)[None, :]
    hull_pen = np.where(hull_ok_frac >= 0.72, 1.0, (hull_ok_frac / 0.72) ** 3)
    if r_direct_m is not None and r_direct_m > 0.003:
        r_prior = np.exp(-0.5 * ((r_cands_m - r_direct_m) / max(0.006, 0.25 * r_direct_m)) ** 2)[:, None]
    else:
        r_prior = 1.0
    score_grid = tot_sc * ds_prior * hull_pen * (0.65 + 0.35 * r_prior)

    best_flat = int(np.argmax(score_grid))
    ri_b, di_b = divmod(best_flat, D_n)
    best_score = float(score_grid[ri_b, di_b])

    # Low-contrast RGB fallback: anchor cleanly to geometric silhouette ring if RGB edge is absent
    if best_score < 2.0:
        if r_direct_m is not None and r_direct_m > 0.003:
            r_fb = float(np.clip(r_direct_m, r_cands_m.min(), r_cands_m.max()))
            z_fb = _retriangulate_ring_z(
                cams[0], xy_w, r_fb, y_target_L, float(np.interp(r_fb, r_cands_m, z0_per_r)), is_bottom=is_bottom
            )
            return z_fb, r_fb, best_score, 0.0
        mid_i = R_n // 2
        return float(z0_per_r[mid_i]), float(r_cands_m[mid_i]), best_score, 0.0

    r_opt = float(r_cands_m[ri_b])
    ds_opt = float(ds_offsets_m[di_b])
    if 0 < di_b < D_n - 1:
        step_d = float(ds_offsets_m[1] - ds_offsets_m[0])
        a, b, c = float(score_grid[ri_b, di_b - 1]), float(score_grid[ri_b, di_b]), float(score_grid[ri_b, di_b + 1])
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-8:
            ds_opt += float(np.clip(0.5 * (a - c) / denom, -0.65, 0.65)) * step_d
    z_opt = float(z0_per_r[ri_b] + ds_opt)
    return z_opt, r_opt, best_score, ds_opt


def _refine_crest_y_outermost(
    gy_mag: np.ndarray,
    gy_coh: np.ndarray,
    ry0: int,
    u_mid_loc: int,
    y_mask: float,
    is_bottom: bool,
) -> float:
    """Refine top/bottom crest row on raw RGB horizontal edges using the OUTERMOST strong peak
    (matching outer glass rim/base rather than the inner wall edge)."""
    y0 = int(round(y_mask)) - ry0
    ylo, yhi = max(1, y0 - 4), min(gy_mag.shape[0] - 2, y0 + 4)
    if yhi <= ylo + 1:
        return y_mask
    u0 = max(0, u_mid_loc - 4)
    u1 = min(gy_mag.shape[1], u_mid_loc + 5)
    patch_g = gy_mag[ylo : yhi + 1, u0:u1]
    patch_c = gy_coh[ylo : yhi + 1, u0:u1]
    prof = (patch_g * (patch_c * patch_c)).mean(axis=1)
    p_max = float(prof.max())
    if p_max <= 3.5:
        return y_mask

    if len(prof) >= 3:
        mid = prof[1:-1]
        pks = np.nonzero((mid >= prof[:-2]) & (mid >= prof[2:]) & (mid >= 0.45 * p_max))[0] + 1
        if len(pks) == 0:
            pk = int(np.argmax(prof))
        else:
            pk = int(pks[-1] if is_bottom else pks[0])
    else:
        pk = int(np.argmax(prof))

    sub = 0.0
    if 0 < pk < len(prof) - 1:
        a, b, c = float(prof[pk - 1]), float(prof[pk]), float(prof[pk + 1])
        den = a - 2.0 * b + c
        if abs(den) > 1e-6:
            sub = float(np.clip(0.5 * (a - c) / den, -0.6, 0.6))
    cand = float(ry0 + ylo + pk) + sub
    if abs(cand - y_mask) <= 3.5:
        return cand
    return y_mask


def _triangulate_dual_limbs_exact(
    rows_both: np.ndarray,
    cam_L: _StereoCam,
    b_m: float,
    d_min: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact roll- & perspective-aware stereo limb triangulation for upright vessels.

    Returns:
        pts_w: (N, 3) 3D axis points in world metres
        r_true: (N,) outer radius in metres at each scanline
        z_cam: (N,) camera depth in metres at each scanline
        eta: (N,) normalized scanline vertical coordinate (y - cy) / fy
    """
    fx, fy, cx, cy = cam_L.fx, cam_L.fy, cam_L.cx, cam_L.cy
    a_cam = cam_L.R_c_w @ _NOM_UP_W  # (a_x, a_y, a_z)

    yf = rows_both[:, 0]
    uL0, uL1, uR0, uR1 = rows_both[:, 1], rows_both[:, 2], rows_both[:, 3], rows_both[:, 4]
    cL = 0.5 * (uL0 + uL1)
    cR = 0.5 * (uR0 + uR1)
    wL_xi = 0.5 * (uL1 - uL0) / fx
    wR_xi = 0.5 * (uR1 - uR0) / fx
    eta = (yf - cy) / fy

    # Skew-line tangency vectors n(xi) = d(xi) x a = p + xi * q
    # Exact for arbitrary camera roll (a_x != 0) and downward pitch (a_z != 0)
    p0 = eta * a_cam[2] - a_cam[1]
    p0_safe = np.where(np.abs(p0) < 0.25, np.copysign(0.25, np.where(p0 == 0.0, 1.0, p0)), p0)
    q_norm2 = float(a_cam[1] * a_cam[1] + a_cam[2] * a_cam[2])
    pq = -a_cam[0] * (a_cam[2] + eta * a_cam[1])

    xi_L_obs = (cL - cx) / fx
    xi_R_obs = (cR - cx) / fx
    xi_L = xi_L_obs.copy()
    xi_R = xi_R_obs.copy()
    z_corr = fx * b_m / np.maximum(cL - cR, d_min)
    r_true = np.clip(0.5 * (wL_xi + wR_xi) * z_corr, 0.002, 0.12)

    for _ in range(3):
        p0_z2 = (p0_safe * z_corr) ** 2
        denom_base = np.maximum(p0_z2 - (r_true ** 2) * q_norm2, 1e-6)
        nL2 = p0_safe ** 2 + (a_cam[0] - xi_L * a_cam[2]) ** 2 + (xi_L * a_cam[1] - eta * a_cam[0]) ** 2
        nR2 = p0_safe ** 2 + (a_cam[0] - xi_R * a_cam[2]) ** 2 + (xi_R * a_cam[1] - eta * a_cam[0]) ** 2
        rL = wL_xi * denom_base / (np.abs(p0_safe) * np.sqrt(np.maximum((z_corr ** 2) * nL2 - r_true ** 2, 1e-6)))
        rR = wR_xi * denom_base / (np.abs(p0_safe) * np.sqrt(np.maximum((z_corr ** 2) * nR2 - r_true ** 2, 1e-6)))
        r_true = np.clip(0.5 * (rL + rR), 0.002, 0.12)

        denom_base = np.maximum(p0_z2 - (r_true ** 2) * q_norm2, 1e-6)
        dxi_L = (r_true ** 2) * (pq + xi_L * q_norm2) / denom_base
        dxi_R = (r_true ** 2) * (pq + xi_R * q_norm2) / denom_base
        xi_L = xi_L_obs - dxi_L
        xi_R = xi_R_obs - dxi_R
        disp_corr = np.maximum((xi_L - xi_R) * fx, d_min)
        z_corr = fx * b_m / disp_corr

    Xc_raw = np.column_stack([xi_L * z_corr, eta * z_corr, z_corr])
    pts_raw = Xc_raw @ cam_L.R_c_w + cam_L.C_w[None, :]

    # Meridian grazing-horizon depth correction + tapered-vessel roll-cone lateral correction
    if len(pts_raw) >= 8:
        h_est = pts_raw[:, 2]
        ord_h = np.argsort(h_est)
        h_ord = h_est[ord_h]
        r_sm = _smooth_1d(r_true[ord_h], sigma=1.4)
        dh = np.gradient(h_ord)
        dh = np.where(np.abs(dh) < 1e-4, np.copysign(1e-4, np.where(dh == 0.0, 1.0, dh)), dh)
        dr_dh_ord = np.clip(np.gradient(r_sm) / dh, -1.1, 1.1)
        dr_dh = np.empty_like(dr_dh_ord)
        dr_dh[ord_h] = dr_dh_ord
        dr_dh_clean = np.where(np.abs(dr_dh) < 0.065, 0.0, dr_dh)

        v_to_cam = cam_L.C_w[None, :] - pts_raw
        sin_th = np.clip(v_to_cam[:, 2] / (np.linalg.norm(v_to_cam, axis=1) + 1e-9), -0.85, 0.85)
        cos_th = np.sqrt(np.maximum(0.0, 1.0 - sin_th * sin_th))

        z_corr = np.maximum(z_corr + r_true * dr_dh_clean * (sin_th * cos_th), 0.05)
        dxi_roll = (r_true * a_cam[0] * dr_dh_clean) / z_corr
        xi_L = xi_L - dxi_roll
        xi_R = xi_R - dxi_roll

        p0_z2 = (p0_safe * z_corr) ** 2
        denom_base = np.maximum(p0_z2 - (r_true ** 2) * q_norm2, 1e-6)
        nL2 = p0_safe ** 2 + (a_cam[0] - xi_L * a_cam[2]) ** 2 + (xi_L * a_cam[1] - eta * a_cam[0]) ** 2
        nR2 = p0_safe ** 2 + (a_cam[0] - xi_R * a_cam[2]) ** 2 + (xi_R * a_cam[1] - eta * a_cam[0]) ** 2
        rL = wL_xi * denom_base / (np.abs(p0_safe) * np.sqrt(np.maximum((z_corr ** 2) * nL2 - r_true ** 2, 1e-6)))
        rR = wR_xi * denom_base / (np.abs(p0_safe) * np.sqrt(np.maximum((z_corr ** 2) * nR2 - r_true ** 2, 1e-6)))
        r_true = np.clip(0.5 * (rL + rR), 0.002, 0.12)

    Xc = np.column_stack([xi_L * z_corr, eta * z_corr, z_corr])
    pts_w = Xc @ cam_L.R_c_w + cam_L.C_w[None, :]
    return pts_w, r_true, z_corr, eta


def _extract_frame_observation(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    cam_L: _StereoCam,
    cam_R: _StereoCam,
    P_mid_m: np.ndarray,
    R_w_c: np.ndarray,
    b_m: float,
    mask_L: np.ndarray,
    mask_R: np.ndarray,
) -> dict[str, Any]:
    """Run single-frame CV-011 geometric extraction; returns a compact observation record."""
    d_min = max(4.0, cam_L.fx * b_m / 4.0)
    ext = _extract_subpixel_stereo_limbs(left_rgb, right_rgb, mask_L, mask_R, d_min=d_min)
    if ext is None:
        return {"ok": False, "reason": "insufficient_mask_or_stereo_overlap"}

    rows_both = ext["rows_both"]
    rows_left = ext["rows_left"]
    rows_right = ext["rows_right"]
    clipped = ext["clipped"]

    has_dual = len(rows_both) >= 4
    has_one_sided = (len(rows_left) >= 6) or (len(rows_right) >= 6)
    if not has_dual and not has_one_sided:
        return {"ok": False, "reason": "no_usable_stereo_limbs", "clipped": clipped}

    if not has_dual:
        use_left = len(rows_left) >= len(rows_right)
        side_rows = rows_left if use_left else rows_right
        return {
            "ok": False,
            "one_sided_only": True,
            "reason": "insufficient_dual_limbs",
            "cam_L": cam_L,
            "cam_R": cam_R,
            "P_mid_m": P_mid_m,
            "R_w_c": R_w_c,
            "b_m": b_m,
            "is_left_limb": use_left,
            "side_rows": side_rows,
            "clipped": clipped,
            "rgb_locked_frac": ext["rgb_locked_frac"],
            "n_both": len(rows_both),
        }

    pts_w, r_true, z_cam_arr, eta_arr = _triangulate_dual_limbs_exact(rows_both, cam_L, b_m, d_min=d_min)

    # Robust 2D transverse center (x_c, y_c) via 2-step Tukey-IRLS
    xy_med = np.median(pts_w[:, :2], axis=0)
    d_lat = np.linalg.norm(pts_w[:, :2] - xy_med[None, :], axis=1)
    mad_lat = max(1.4826 * float(np.median(d_lat)), 0.0005)
    w_pts = _tukey_weights(d_lat, 3.8 * mad_lat)
    if float(w_pts.sum()) < 1e-6:
        w_pts = np.ones(len(pts_w), dtype=np.float64)
    xy_frame = np.sum(pts_w[:, :2] * w_pts[:, None], axis=0) / float(w_pts.sum())

    d_lat2 = np.linalg.norm(pts_w[:, :2] - xy_frame[None, :], axis=1)
    mad_lat = max(1.4826 * float(np.median(d_lat2)), 0.0005)
    w_pts = _tukey_weights(d_lat2, 3.6 * mad_lat)
    if float(w_pts.sum()) > 1e-6:
        xy_frame = np.sum(pts_w[:, :2] * w_pts[:, None], axis=0) / float(w_pts.sum())

    inlier_mask = w_pts > 0.15
    if int(inlier_mask.sum()) < 3:
        inlier_mask = np.ones(len(pts_w), dtype=bool)
    z_inliers = pts_w[inlier_mask, 2]
    r_inliers = r_true[inlier_mask]
    z_cam_med = float(np.median(z_cam_arr[inlier_mask]))
    z_hi_limb = float(np.percentile(z_inliers, 97))
    z_lo_limb = float(np.percentile(z_inliers, 3))

    p_mid_w = np.array([xy_frame[0], xy_frame[1], 0.5 * (z_hi_limb + z_lo_limb)], dtype=np.float64)
    v_to_cam = P_mid_m - p_mid_w
    dist_3d = float(np.linalg.norm(v_to_cam)) + 1e-9
    sin_el = abs(float(v_to_cam[2])) / dist_3d
    cos_el = math.sqrt(max(1e-4, 1.0 - sin_el * sin_el))
    tan_el = sin_el / cos_el

    # Calibrated anisotropic 2x2 transverse information matrix I_xy (in m^-2)
    v_xy = -v_to_cam[:2]
    v_xy_norm = float(np.linalg.norm(v_xy))
    if v_xy_norm > 1e-6:
        v_xy = v_xy / v_xy_norm
    else:
        fwd_xy = R_w_c[:2, 2]
        v_xy = fwd_xy / (float(np.linalg.norm(fwd_xy)) + 1e-9)
    t_xy = np.array([-v_xy[1], v_xy[0]], dtype=np.float64)

    sigma_px = 0.65 if ext["rgb_locked_frac"] >= 0.4 else 1.05
    n_eff = min(float(inlier_mask.sum()), 16.0)
    s_lat_1 = (z_cam_med / cam_L.fx) * sigma_px
    s_dep_1 = ((z_cam_med * z_cam_med) / (cam_L.fx * b_m)) * (1.4142 * sigma_px)
    var_lat = (s_lat_1 ** 2) / max(n_eff, 1.0) + (0.00055 ** 2) + (0.45 * mad_lat) ** 2
    var_dep = (s_dep_1 ** 2) / max(n_eff, 1.0) + (0.0011 ** 2) + (0.45 * mad_lat) ** 2
    I_xy = (1.0 / var_lat) * np.outer(t_xy, t_xy) + (1.0 / var_dep) * np.outer(v_xy, v_xy)

    _, gyL_rgb, magL, _, _, (rx0L, ry0L, _, _) = ext["gL"]
    gy_mag_L = np.sqrt((gyL_rgb * gyL_rgb).sum(axis=2))
    gy_coh_L = gy_mag_L / (magL + 1e-5)

    z_span_vis = max(z_hi_limb - z_lo_limb, 0.02)
    z_probe_lo = z_lo_limb - max(0.18, 0.8 * max(z_span_vis, 0.05))
    z_probe_hi = z_hi_limb + max(0.18, 0.8 * max(z_span_vis, 0.05))

    ord_z_in = np.argsort(z_inliers)
    k_edge = max(2, len(ord_z_in) // 6)
    r_bot_limb = float(np.median(r_inliers[ord_z_in[:k_edge]]))
    r_top_limb = float(np.median(r_inliers[ord_z_in[-k_edge:]]))

    # --- Top rim ---
    has_top_obs = not clipped["top"]
    y_top_raw = ext["y_top_mask"]
    ds_top_opt = 0.0
    pk_rim = 0.0
    if has_top_obs:
        uv_top_mid = cam_L.project(np.array([[xy_frame[0], xy_frame[1], z_hi_limb]]))[0]
        u_top_mid = int(np.clip(round(uv_top_mid[0]) - rx0L, 3, gy_mag_L.shape[1] - 4))
        y_top_raw = _refine_crest_y_outermost(gy_mag_L, gy_coh_L, ry0L, u_top_mid, ext["y_top_mask"], is_bottom=False)

        r_top_direct = None
        if ext["hw_top_direct_px"] is not None:
            z_cam_top_approx = max(float(((np.array([xy_frame[0], xy_frame[1], z_hi_limb]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)
            r_top_direct = float(np.clip(ext["hw_top_direct_px"] * z_cam_top_approx / cam_L.fx, 0.004, 0.10))
        r_top_seed = r_top_direct if r_top_direct is not None else r_top_limb
        r_top_cands = np.unique(np.clip(np.concatenate([
            np.linspace(max(0.004, min(r_top_limb, r_top_seed) * 0.55), max(r_top_limb, r_top_seed) * 1.12, 9),
            np.array([r_top_seed, r_top_limb]),
        ]), 0.004, 0.100))
        ds_rim = np.linspace(-0.006, 0.005, 15)
        z_top_frame, r_lip_frame, pk_rim, ds_top_opt = _localize_stereo_ring_2d(
            xy_frame, z_probe_lo, z_probe_hi, r_top_cands, r_top_direct, y_top_raw,
            ds_rim, 0.0, [cam_L, cam_R], [ext["gL"], ext["gR"]], is_bottom=False,
        )
    else:
        z_top_frame = z_hi_limb + 0.03 * z_span_vis
        r_lip_frame = r_top_limb

    # --- Bottom base ---
    has_bot_obs = not clipped["bottom"]
    y_bot_raw = ext["y_bot_mask"]
    ds_bot_opt = 0.0
    pk_base = 0.0
    if has_bot_obs:
        uv_bot_mid = cam_L.project(np.array([[xy_frame[0], xy_frame[1], z_lo_limb]]))[0]
        u_bot_mid = int(np.clip(round(uv_bot_mid[0]) - rx0L, 3, gy_mag_L.shape[1] - 4))
        y_bot_raw = _refine_crest_y_outermost(gy_mag_L, gy_coh_L, ry0L, u_bot_mid, ext["y_bot_mask"], is_bottom=True)

        r_bot_direct = None
        if ext["hw_bot_direct_px"] is not None:
            z_cam_bot_approx = max(float(((np.array([xy_frame[0], xy_frame[1], z_lo_limb]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)
            r_bot_direct = float(np.clip(ext["hw_bot_direct_px"] * z_cam_bot_approx / cam_L.fx, 0.005, 0.10))
        r_bot_seed = r_bot_direct if r_bot_direct is not None else r_bot_limb
        r_bot_cands = np.unique(np.clip(np.concatenate([
            np.linspace(max(0.005, min(r_bot_limb, r_bot_seed) * 0.50), max(r_bot_limb, r_bot_seed) * 1.10, 9),
            np.array([r_bot_seed, r_bot_limb]),
        ]), 0.005, 0.100))
        ds_base = np.linspace(-0.0035, 0.0025, 13)
        z_bot_frame, r_base_frame, pk_base, ds_bot_opt = _localize_stereo_ring_2d(
            xy_frame, z_probe_lo, z_probe_hi, r_bot_cands, r_bot_direct, y_bot_raw,
            ds_base, 0.0005, [cam_L, cam_R], [ext["gL"], ext["gR"]], is_bottom=True,
        )
    else:
        z_bot_frame = z_lo_limb - 0.03 * z_span_vis
        r_base_frame = r_bot_limb

    if z_top_frame - z_bot_frame < 0.015:
        z_c_tmp = 0.5 * (z_top_frame + z_bot_frame)
        z_bot_frame = z_c_tmp - 0.010
        z_top_frame = z_c_tmp + 0.010

    z_cam_top_raw = max(float(((np.array([xy_frame[0], xy_frame[1], z_top_frame]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)
    z_cam_bot_raw = max(float(((np.array([xy_frame[0], xy_frame[1], z_bot_frame]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)

    sigma_v_m = (z_cam_med / cam_L.fy) * (0.9 if ext["rgb_locked_frac"] >= 0.4 else 1.4)
    sigma_r_tan = 0.0020 * tan_el
    var_z_ray = sigma_v_m ** 2 + sigma_r_tan ** 2 + (0.0008 ** 2)
    var_z_single = var_z_ray + var_dep * (tan_el ** 2)

    return {
        "ok": True,
        "one_sided_only": False,
        "cam_L": cam_L,
        "cam_R": cam_R,
        "P_mid_m": P_mid_m,
        "R_w_c": R_w_c,
        "b_m": b_m,
        "xy_frame": xy_frame,
        "I_xy": I_xy,
        "var_lat": var_lat,
        "var_dep": var_dep,
        "z_cam_med": z_cam_med,
        "z_cam_top_raw": z_cam_top_raw,
        "z_cam_bot_raw": z_cam_bot_raw,
        "sin_el": sin_el,
        "tan_el": tan_el,
        "mad_lat": mad_lat,
        "n_both": len(rows_both),
        "n_inliers": int(inlier_mask.sum()),
        "rgb_locked_frac": ext["rgb_locked_frac"],
        "clipped": clipped,
        "has_top_obs": has_top_obs,
        "y_top_raw": y_top_raw,
        "z_top_frame": z_top_frame,
        "r_lip_frame": r_lip_frame,
        "ds_top_opt": ds_top_opt,
        "pk_rim": pk_rim,
        "has_bot_obs": has_bot_obs,
        "y_bot_raw": y_bot_raw,
        "z_bot_frame": z_bot_frame,
        "r_base_frame": r_base_frame,
        "ds_bot_opt": ds_bot_opt,
        "pk_base": pk_base,
        "var_z_ray": var_z_ray,
        "var_z_single": var_z_single,
        "limb_eta": eta_arr[inlier_mask].copy(),
        "limb_z_raw": z_inliers.copy(),
        "limb_z_cam_raw": z_cam_arr[inlier_mask].copy(),
        "limb_r_raw": r_inliers.copy(),
    }


def _eval_radius_at_z(
    z_samples: np.ndarray,
    r_samples: np.ndarray,
    w_samples: np.ndarray,
    z_query: float,
    height_m: float,
) -> float:
    """Evaluate outer radius at `z_query` from weighted `(z, r)` observations using local
    Gaussian kernel weighting and robust weighted median."""
    if len(z_samples) == 0:
        return 0.030
    dz = np.abs(z_samples - z_query)
    band = max(0.0045, 0.045 * height_m)
    k_w = np.exp(-0.5 * (dz / band) ** 2)
    comb_w = w_samples * k_w
    if float(comb_w.sum()) < 1e-6:
        nearest = np.argsort(dz)[: max(3, min(8, len(dz)))]
        return _weighted_median(r_samples[nearest], w_samples[nearest])
    return _weighted_median(r_samples, comb_w)


def _retriangulate_limbs_for_xy(
    rec: dict[str, Any],
    xy_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-intersect each stored scanline plane with the refined vertical axis `(xy_w[0], xy_w[1], z)`
    to remove stereo depth noise from per-slice heights `z` and radii `r`."""
    cam_L: _StereoCam = rec["cam_L"]
    a_c = cam_L.R_c_w @ _NOM_UP_W
    o_c = cam_L.R_c_w @ (np.array([xy_w[0], xy_w[1], 0.0], dtype=np.float64) - cam_L.C_w)
    eta = rec["limb_eta"]
    denom = a_c[1] - eta * a_c[2]
    denom = np.where(np.abs(denom) < 0.25, np.copysign(0.25, np.where(denom == 0.0, -1.0, denom)), denom)
    z_ref = (eta * o_c[2] - o_c[1]) / denom
    z_cam_ref = np.maximum(o_c[2] + z_ref * a_c[2], 0.05)
    scale = np.clip(z_cam_ref / np.maximum(rec["limb_z_cam_raw"], 0.05), 0.70, 1.35)
    r_ref = np.clip(rec["limb_r_raw"] * scale, 0.002, 0.12)
    return z_ref, r_ref


def _one_sided_xy_update(
    rec: dict[str, Any],
    xy_prior: np.ndarray,
    z_samples: np.ndarray,
    r_samples: np.ndarray,
    w_samples: np.ndarray,
    height_m: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate weak transverse (x_c, y_c) update from a single unclipped stereo limb using the
    fused prior radius profile r(z)."""
    cam_L: _StereoCam = rec["cam_L"]
    side_rows = rec["side_rows"]
    if len(side_rows) < 6:
        return None
    yf, uL_e, uR_e = side_rows[:, 0], side_rows[:, 1], side_rows[:, 2]
    d_min = max(4.0, cam_L.fx * rec["b_m"] / 4.0)
    z_e = cam_L.fx * rec["b_m"] / np.maximum(uL_e - uR_e, d_min)
    Xc_e = np.column_stack([
        (uL_e - cam_L.cx) * z_e / cam_L.fx,
        (yf - cam_L.cy) * z_e / cam_L.fy,
        z_e,
    ])
    pts_limb_w = Xc_e @ cam_L.R_c_w + cam_L.C_w[None, :]
    v_xy = xy_prior - rec["P_mid_m"][:2]
    v_norm = float(np.linalg.norm(v_xy))
    if v_norm < 1e-6:
        return None
    v_dir = v_xy / v_norm
    right_xy = rec["R_w_c"][:2, 0]
    right_norm = float(np.linalg.norm(right_xy))
    if right_norm < 1e-6:
        return None
    right_dir = right_xy / right_norm
    sgn = +1.0 if rec["is_left_limb"] else -1.0

    r_prior = np.array([
        _eval_radius_at_z(z_samples, r_samples, w_samples, float(zw), height_m)
        for zw in pts_limb_w[:, 2]
    ], dtype=np.float64)
    xy_pts = pts_limb_w[:, :2] + (sgn * r_prior[:, None]) * right_dir[None, :]
    xy_est = np.median(xy_pts, axis=0)
    if float(np.linalg.norm(xy_est - xy_prior)) > 0.035:
        return None

    z_med = float(np.median(z_e))
    s_lat = max((z_med / cam_L.fx) * 2.5, 0.004)
    s_dep = max((z_med * z_med / (cam_L.fx * rec["b_m"])) * 3.0, 0.008)
    t_dir = np.array([-v_dir[1], v_dir[0]], dtype=np.float64)
    I_side = 0.25 * ((1.0 / (s_lat ** 2)) * np.outer(t_dir, t_dir) + (1.0 / (s_dep ** 2)) * np.outer(v_dir, v_dir))
    return xy_est, I_side


def _format_single_frame_output(rec: dict[str, Any], t0: float, mode_u: str) -> dict[str, Any]:
    """Assemble output dict from a single dual-limb observation (M4)."""
    xy = rec["xy_frame"]
    z_bot = float(rec["z_bot_frame"])
    z_top = float(rec["z_top_frame"])
    height_m = max(z_top - z_bot, 0.015)
    z_grasp = z_bot + 0.35 * height_m

    z_all = np.concatenate([[z_bot], rec["limb_z_raw"], [z_top]])
    r_all = np.concatenate([[rec["r_base_frame"]], rec["limb_r_raw"], [rec["r_lip_frame"]]])
    w_all = np.ones_like(z_all)
    w_all[0] = 0.6 if rec["has_bot_obs"] else 0.1
    w_all[-1] = 0.6 if rec["has_top_obs"] else 0.1
    r_grasp = _eval_radius_at_z(z_all, r_all, w_all, z_grasp, height_m)

    cov_xy = np.linalg.inv(rec["I_xy"] + np.eye(2) * 1e-6)
    var_z = float(rec["var_z_single"])
    if not rec["has_top_obs"] or not rec["has_bot_obs"]:
        var_z += (0.018 ** 2)
    sigma_mm = math.sqrt(max(float(np.trace(cov_xy)) + var_z, 1e-10)) * 1e3

    return {
        "ok": True,
        "grasp_world_mm": np.array([xy[0] * 1e3, xy[1] * 1e3, z_grasp * 1e3], dtype=np.float64),
        "diam_mm": float(2.0 * r_grasp * 1e3),
        "z_bottom_mm": float(z_bot * 1e3),
        "z_top_mm": float(z_top * 1e3),
        "sigma_mm": round(float(sigma_mm), 3),
        "reason": "",
        "diagnostics": {
            "mode": mode_u,
            "n_both": int(rec["n_both"]),
            "n_frames": 1,
            "clipped": dict(rec["clipped"]),
            "rgb_locked_frac": round(float(rec["rgb_locked_frac"]), 3),
            "used_prior_z": False,
            "outlier_rejected": False,
            "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
        },
    }


def _fuse_m5_state(
    obs_list: list[dict[str, Any]],
    latest_rec: dict[str, Any],
    t0: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Multi-frame SRIF fusion across stored trajectory observations with exact top/bottom
    ray re-triangulation and border-clipping isolation."""
    xys = np.array([r["xy_frame"] for r in obs_list], dtype=np.float64)
    init_ws = np.array([1.0 / max(r["var_dep"], 1e-8) for r in obs_list], dtype=np.float64)
    xy_med = np.array([
        _weighted_median(xys[:, 0], init_ws),
        _weighted_median(xys[:, 1], init_ws),
    ], dtype=np.float64)

    rob_ws = np.ones(len(obs_list), dtype=np.float64)
    if len(obs_list) >= 2:
        for i, r in enumerate(obs_list):
            d_m = float(np.linalg.norm(r["xy_frame"] - xy_med))
            gate = max(0.018, 3.0 * math.sqrt(r["var_dep"]))
            if d_m > gate:
                rob_ws[i] = math.exp(-0.5 * ((d_m - gate) / max(0.010, 0.5 * gate)) ** 2)
                if d_m > max(0.045, 5.5 * math.sqrt(r["var_dep"])):
                    rob_ws[i] = 0.0

    xy_fused = xy_med.copy()
    I_xy_sum = np.eye(2, dtype=np.float64) * 1e-3
    for _pass in range(2):
        I_xy_sum = np.eye(2, dtype=np.float64) * 1e-3
        b_xy_sum = np.zeros(2, dtype=np.float64)
        for i, r in enumerate(obs_list):
            rw = rob_ws[i]
            if rw <= 1e-5:
                continue
            I_i = r["I_xy"] * rw
            I_xy_sum += I_i
            b_xy_sum += I_i @ r["xy_frame"]
        xy_fused = np.linalg.solve(I_xy_sum, b_xy_sum)
        if len(obs_list) >= 3 and _pass == 0:
            for i, r in enumerate(obs_list):
                d_m = float(np.linalg.norm(r["xy_frame"] - xy_fused))
                gate = max(0.015, 2.8 * math.sqrt(r["var_dep"]))
                if d_m <= gate:
                    rob_ws[i] = 1.0
                elif d_m > max(0.045, 5.5 * math.sqrt(r["var_dep"])):
                    rob_ws[i] = 0.0
                else:
                    rob_ws[i] = math.exp(-0.5 * ((d_m - gate) / max(0.010, 0.5 * gate)) ** 2)

    all_z = []
    all_r = []
    all_w = []
    for i, r in enumerate(obs_list):
        if rob_ws[i] <= 1e-4:
            continue
        z_ref, r_ref = _retriangulate_limbs_for_xy(r, xy_fused)
        w_frame = rob_ws[i] / max(r["z_cam_med"] ** 2, 0.02)
        all_z.append(z_ref)
        all_r.append(r_ref)
        all_w.append(np.full(len(z_ref), w_frame, dtype=np.float64))

    z_samples = np.concatenate(all_z) if all_z else np.zeros(0, dtype=np.float64)
    r_samples = np.concatenate(all_r) if all_r else np.zeros(0, dtype=np.float64)
    w_samples = np.concatenate(all_w) if all_w else np.zeros(0, dtype=np.float64)

    used_one_sided = False
    if latest_rec.get("one_sided_only", False) and len(z_samples) >= 4:
        h_est_tmp = max(float(z_samples.max() - z_samples.min()), 0.04)
        side_upd = _one_sided_xy_update(latest_rec, xy_fused, z_samples, r_samples, w_samples, h_est_tmp)
        if side_upd is not None:
            xy_side, I_side = side_upd
            I_xy_sum = I_xy_sum + I_side
            xy_fused = np.linalg.solve(I_xy_sum, (I_xy_sum - I_side) @ xy_fused + I_side @ xy_side)
            used_one_sided = True

    # Re-triangulate all UNCLIPPED top and bottom observations against xy_fused
    z_top_vals, z_top_ws = [], []
    z_bot_vals, z_bot_ws = [], []

    for i, r in enumerate(obs_list):
        rw = rob_ws[i]
        if rw <= 1e-4:
            continue
        cam_L: _StereoCam = r["cam_L"]

        if r["has_top_obs"]:
            z_cam_top_new = max(float(((np.array([xy_fused[0], xy_fused[1], r["z_top_frame"]]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)
            scale_t = float(np.clip(z_cam_top_new / max(r["z_cam_top_raw"], 0.05), 0.75, 1.30))
            r_lip_ref = float(np.clip(r["r_lip_frame"] * scale_t, 0.004, 0.100))
            z_s0_ref = _retriangulate_ring_z(
                cam_L, xy_fused, r_lip_ref, r["y_top_raw"], r["z_top_frame"] - r["ds_top_opt"], is_bottom=False
            )
            z_top_k = z_s0_ref + r["ds_top_opt"]
            w_t = rw / max(r["var_z_ray"], 1e-8)
            z_top_vals.append(z_top_k)
            z_top_ws.append(w_t)

        if r["has_bot_obs"]:
            z_cam_bot_new = max(float(((np.array([xy_fused[0], xy_fused[1], r["z_bot_frame"]]) - cam_L.C_w) @ cam_L.R_c_w.T)[2]), 0.05)
            scale_b = float(np.clip(z_cam_bot_new / max(r["z_cam_bot_raw"], 0.05), 0.75, 1.30))
            r_base_ref = float(np.clip(r["r_base_frame"] * scale_b, 0.005, 0.100))
            z_s0_ref = _retriangulate_ring_z(
                cam_L, xy_fused, r_base_ref, r["y_bot_raw"], r["z_bot_frame"] - r["ds_bot_opt"], is_bottom=True
            )
            z_bot_k = z_s0_ref + r["ds_bot_opt"]
            w_b = rw / max(r["var_z_ray"], 1e-8)
            z_bot_vals.append(z_bot_k)
            z_bot_ws.append(w_b)

    def _fuse_1d(vals: list[float], ws: list[float], fallback: float) -> tuple[float, float]:
        if not vals:
            return fallback, (0.018 ** 2)
        v_arr = np.array(vals, dtype=np.float64)
        w_arr = np.array(ws, dtype=np.float64)
        med = _weighted_median(v_arr, w_arr)
        if len(v_arr) >= 3:
            res = np.abs(v_arr - med)
            mad = max(1.4826 * float(np.median(res)), 0.0015)
            w_rob = w_arr * _tukey_weights(res, 3.5 * mad)
            if float(w_rob.sum()) > 1e-6:
                w_arr = w_rob
        w_sum = float(w_arr.sum())
        return float(np.sum(v_arr * w_arr) / w_sum), 1.0 / max(w_sum, 1.0)

    vis_z_max = float(z_samples.max()) if len(z_samples) else float(obs_list[-1]["z_top_frame"])
    vis_z_min = float(z_samples.min()) if len(z_samples) else float(obs_list[-1]["z_bot_frame"])

    z_top_fused, var_z_top = _fuse_1d(z_top_vals, z_top_ws, vis_z_max + 0.005)
    z_bot_fused, var_z_bot = _fuse_1d(z_bot_vals, z_bot_ws, vis_z_min - 0.005)

    if z_top_fused - z_bot_fused < 0.018:
        zc = 0.5 * (z_top_fused + z_bot_fused)
        z_bot_fused = zc - 0.010
        z_top_fused = zc + 0.010

    height_m = float(np.clip(z_top_fused - z_bot_fused, 0.018, 0.480))
    z_grasp = z_bot_fused + 0.35 * height_m
    r_grasp = _eval_radius_at_z(z_samples, r_samples, w_samples, z_grasp, height_m)

    cov_xy = np.linalg.inv(I_xy_sum + np.eye(2) * 1e-6)
    var_z_grasp = (0.65 ** 2) * var_z_bot + (0.35 ** 2) * var_z_top + (0.0005 ** 2)
    sigma_mm = math.sqrt(max(float(np.trace(cov_xy)) + var_z_grasp, 1e-10)) * 1e3

    latest_clipped = dict(latest_rec.get("clipped", {}))
    outlier_rejected = (not latest_rec.get("one_sided_only", False)) and (rob_ws[-1] < 0.1)
    used_prior_z = bool(
        (latest_clipped.get("top", False) and len(z_top_vals) > 0)
        or (latest_clipped.get("bottom", False) and len(z_bot_vals) > 0)
    )

    out = {
        "ok": True,
        "grasp_world_mm": np.array([xy_fused[0] * 1e3, xy_fused[1] * 1e3, z_grasp * 1e3], dtype=np.float64),
        "diam_mm": float(2.0 * r_grasp * 1e3),
        "z_bottom_mm": float(z_bot_fused * 1e3),
        "z_top_mm": float(z_top_fused * 1e3),
        "sigma_mm": round(float(sigma_mm), 3),
        "reason": "",
        "diagnostics": {
            "mode": "M5",
            "n_both": int(latest_rec.get("n_both", 0)),
            "n_frames": len(obs_list),
            "clipped": latest_clipped,
            "rgb_locked_frac": round(float(latest_rec.get("rgb_locked_frac", 0.0)), 3),
            "used_prior_z": used_prior_z,
            "used_one_sided": used_one_sided,
            "outlier_rejected": outlier_rejected,
            "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
        },
    }
    new_state = {
        "obs_list": list(obs_list),
        "last_ok_out": out,
    }
    return out, new_state


def _fail_out(
    reason: str,
    mode_u: str,
    t0: float,
    clipped: dict[str, bool] | None = None,
    n_frames: int = 0,
) -> dict[str, Any]:
    return {
        "ok": False,
        "grasp_world_mm": None,
        "diam_mm": None,
        "z_bottom_mm": None,
        "z_top_mm": None,
        "sigma_mm": None,
        "reason": reason,
        "diagnostics": {
            "mode": mode_u,
            "n_both": 0,
            "n_frames": n_frames,
            "clipped": dict(clipped) if clipped is not None else {},
            "latency_ms": round((time.perf_counter() - t0) * 1e3, 3),
        },
    }


def estimate(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    K: np.ndarray,
    B_mm: float,
    P_world_mm: np.ndarray,
    R_world_from_cam: np.ndarray,
    state: dict[str, Any] | None,
    mask_L: np.ndarray,
    mask_R: np.ndarray,
    mode: str = "M5",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Estimate upright transparent vessel grasp point (35% height on symmetry axis), outer
    diameter, and bottom/top world Z from a parallel stereo RGB + mask pair.

    Args:
        left_rgb: uint8 (H, W, 3) left camera RGB image.
        right_rgb: uint8 (H, W, 3) right camera RGB image.
        K: (3, 3) camera intrinsics matrix (pixel-center convention).
        B_mm: Stereo baseline in millimetres (> 0).
        P_world_mm: (3,) midpoint between left and right optical centers in world mm.
        R_world_from_cam: (3, 3) rotation whose columns are `[right, down, forward]` in world.
        state: Previous trajectory state (`None` for first frame or stateless `M4`).
        mask_L: bool (H, W) single-object target mask in left image (may touch borders).
        mask_R: bool (H, W) single-object target mask in right image (may touch borders).
        mode: `"M4"` (stateless single-frame) or `"M5"` (stateful multi-frame SRIF).

    Returns:
        (out, next_state)
    """
    t0 = time.perf_counter()
    mode_u = str(mode).strip().upper()
    if mode_u not in ("M4", "M5"):
        return _fail_out(f"invalid_mode:{mode}", mode_u, t0), state

    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.shape != (3, 3) or K_arr[0, 0] <= 0.0 or K_arr[1, 1] <= 0.0:
        return _fail_out("invalid_intrinsics", mode_u, t0), (None if mode_u == "M4" else state)

    b_m = float(B_mm) * 1e-3
    if not math.isfinite(b_m) or b_m <= 1e-6:
        return _fail_out("invalid_baseline", mode_u, t0), (None if mode_u == "M4" else state)

    P_mid_m = np.asarray(P_world_mm, dtype=np.float64).reshape(3) * 1e-3
    R_w_c = np.asarray(R_world_from_cam, dtype=np.float64).reshape(3, 3)
    if not (np.all(np.isfinite(P_mid_m)) and np.all(np.isfinite(R_w_c))):
        return _fail_out("invalid_pose", mode_u, t0), (None if mode_u == "M4" else state)

    mL_raw = np.asarray(mask_L, dtype=bool)
    mR_raw = np.asarray(mask_R, dtype=bool)
    if mL_raw.ndim != 2 or mR_raw.ndim != 2 or mL_raw.shape != mR_raw.shape:
        return _fail_out("invalid_mask_shape", mode_u, t0), (None if mode_u == "M4" else state)

    img_L = np.asarray(left_rgb)
    img_R = np.asarray(right_rgb)
    if img_L.shape[:2] != mL_raw.shape or img_R.shape[:2] != mR_raw.shape:
        return _fail_out("image_mask_shape_mismatch", mode_u, t0), (None if mode_u == "M4" else state)

    if int(mL_raw.sum()) < 40 or int(mR_raw.sum()) < 40:
        n_prev = len(state["obs_list"]) if (mode_u == "M5" and isinstance(state, dict) and "obs_list" in state) else 0
        return _fail_out("empty_or_tiny_mask", mode_u, t0, n_frames=n_prev), (None if mode_u == "M4" else state)

    mL = _clean_mask(mL_raw)
    mR = _clean_mask(mR_raw)

    fx, fy, cx, cy = float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    R_c_w = R_w_c.T
    right_w = R_w_c[:, 0]
    cam_L = _StereoCam(fx=fx, fy=fy, cx=cx, cy=cy, R_c_w=R_c_w, C_w=P_mid_m - 0.5 * b_m * right_w)
    cam_R = _StereoCam(fx=fx, fy=fy, cx=cx, cy=cy, R_c_w=R_c_w, C_w=P_mid_m + 0.5 * b_m * right_w)

    rec = _extract_frame_observation(img_L, img_R, cam_L, cam_R, P_mid_m, R_w_c, b_m, mL, mR)

    if mode_u == "M4":
        if not rec["ok"]:
            return _fail_out(rec.get("reason", "estimation_failed"), "M4", t0, clipped=rec.get("clipped")), None
        return _format_single_frame_output(rec, t0, "M4"), None

    prev_obs: list[dict[str, Any]] = []
    if isinstance(state, dict) and isinstance(state.get("obs_list"), list):
        prev_obs = list(state["obs_list"])

    if not rec["ok"]:
        if rec.get("one_sided_only", False) and len(prev_obs) >= 1:
            return _fuse_m5_state(prev_obs, rec, t0)
        return _fail_out(
            rec.get("reason", "estimation_failed"), "M5", t0,
            clipped=rec.get("clipped"), n_frames=len(prev_obs),
        ), state

    obs_list = prev_obs + [rec]
    if len(obs_list) > 32:
        obs_list = obs_list[-32:]

    return _fuse_m5_state(obs_list, rec, t0)
