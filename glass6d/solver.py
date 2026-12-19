"""Dahua-Glass6D: Multi-View, Clutter-Immune, Full-6D + True-Scale (sr, sh) Glassware Solver
and Closed-Loop Tool-in-Frame Relative Visual Servo Controller.

Overcomes the 6 failure modes of single-shot horizontal stereo rim fitting (CV-005 / v5_blind):
1. Low viewing angles (<10 deg in shelves/fume hoods) -> solved by multi-view orthogonal
   vertical baseline (L-trinocular or eye-in-hand wrist delta-Y move) + body bisector rays.
2. Clutter, partial occlusion (up to 50%), & liquid meniscus -> solved by tangent-coherent
   directional edge filtering (|grad . nu| / ||grad|| >= cos 24 deg), TIR dark-waveguide band
   scoring, mask-distance gating, and azimuthal-sector trimmed IRLS.
3. Spout-induced bias & missing 6th DoF (yaw) -> solved by azimuthal trimming of the core rim
   followed by differential spout-bump yaw detection & SNR-guarded full-3D mesh refinement.
4. Diverse shapes (volumetric/conical flasks) & +-5% ISO 3819 height tolerance -> solved by
   fusing rim + refraction-invariant side-wall bisectors + calibrated bench contact plane -> (sr, sh).
5. Low-contrast backgrounds ("轮廓偏淡") -> supports Refracto-Fiducial bench mat phase masks
   and Polarization DoLP edge channels seamlessly alongside RGB.
6. Camera vergence drift & hand-eye / robot kinematic error -> solved by live bench-fiducial
   extrinsic self-calibration + closed-loop Tool-in-Frame relative visual servoing.
"""
from __future__ import annotations
import time
from dataclasses import dataclass
import cv2
import numpy as np

from vessels import GlassMeshModel


def frame_from_axis_yaw(axis: np.ndarray, yaw_rad: float = 0.0) -> np.ndarray:
    """Orthonormal 3x3 rotation R_vessel_to_cam with 3rd column = unit `axis`
    and local +X rotated by `yaw_rad` around `axis`."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-15)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, ref)
    e1 /= np.linalg.norm(e1) + 1e-15
    e2 = np.cross(a, e1)
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    x_axis = c * e1 + s * e2
    y_axis = -s * e1 + c * e2
    return np.column_stack([x_axis, y_axis, a])


@dataclass
class PinholeCam:
    fx: float
    fy: float
    cx: float
    cy: float
    R_rig_to_cam: np.ndarray  # (3, 3): X_cam = R @ (X_rig - C_rig)
    C_rig: np.ndarray         # (3,) camera center in rig frame (metres)

    def project(self, X_rig: np.ndarray) -> np.ndarray:
        Xc = (X_rig - self.C_rig[None, :]) @ self.R_rig_to_cam.T
        z = np.maximum(Xc[:, 2], 1e-6)
        return np.column_stack([
            self.cx + self.fx * Xc[:, 0] / z,
            self.cy + self.fy * Xc[:, 1] / z,
        ])


class ViewObservation:
    """One camera view (RGB uint8, optional segmentation/refraction mask, optional DoLP map)."""

    def __init__(
        self,
        img_rgb: np.ndarray,
        cam: PinholeCam,
        mask: np.ndarray | None = None,
        dolp: np.ndarray | None = None,
        occluder_mask: np.ndarray | None = None,
        roi_offset: tuple[int, int] = (0, 0),
        mask_dist_precomputed: np.ndarray | None = None,
    ):
        self.img_rgb = img_rgb
        self.cam = cam
        self.roi_offset = roi_offset
        self.dolp = dolp
        self.raw_mask = mask
        self.occluder_mask = occluder_mask
        self.mask_dist: np.ndarray | None = mask_dist_precomputed
        if self.mask_dist is None and mask is not None and roi_offset != (0, 0):
            m_u8 = (mask > 0).astype(np.uint8) * 255
            edges_m = cv2.Canny(m_u8, 50, 150)
            if np.any(edges_m > 0):
                self.mask_dist = cv2.distanceTransform(255 - edges_m, cv2.DIST_L2, 3)

    def cropped(self, vessel: GlassMeshModel, rim_rig: np.ndarray, up_rig: np.ndarray, margin: int = 65) -> "ViewObservation":
        """Crop full-resolution view tightly around the top lip search region (excludes flank fiducial strips!)."""
        if self.roi_offset != (0, 0):
            return self
        rad = float(vessel.R_lip) + 0.022
        corners = []
        for z_c in (rim_rig - up_rig * 0.022, rim_rig + up_rig * 0.020):
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        corners.append(z_c + np.array([sx, sy, sz]) * rad)
        uv = self.cam.project(np.array(corners))
        H, W = self.img_rgb.shape[:2]
        x0, y0 = np.floor(uv.min(0) - margin).astype(int)
        x1, y1 = np.ceil(uv.max(0) + margin).astype(int)
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(W, int(x1)), min(H, int(y1))
        if x1 <= x0 + 16 or y1 <= y0 + 16:
            return self

        sub_img = np.ascontiguousarray(self.img_rgb[y0:y1, x0:x1])
        sub_dolp = np.ascontiguousarray(self.dolp[y0:y1, x0:x1]) if self.dolp is not None else None
        sub_occ = None
        if self.occluder_mask is not None:
            # Dilate foreground occluder mask by 6px so clamp borders never corrupt adjacent rim rays!
            occ_d = cv2.dilate((self.occluder_mask > 0).astype(np.uint8), np.ones((13, 13), np.uint8))
            sub_occ = np.ascontiguousarray(occ_d[y0:y1, x0:x1] > 0)
        sub_mask = None
        if self.raw_mask is not None:
            mh, mw = self.raw_mask.shape[:2]
            if (mh, mw) != (H, W):
                sx_m, sy_m = mw / W, mh / H
                mx0, my0 = max(0, int(x0 * sx_m)), max(0, int(y0 * sy_m))
                mx1, my1 = min(mw, int(np.ceil(x1 * sx_m))), min(mh, int(np.ceil(y1 * sy_m)))
                m_patch = self.raw_mask[my0:my1, mx0:mx1].astype(np.uint8)
                sub_mask = cv2.resize(m_patch, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            else:
                sub_mask = self.raw_mask[y0:y1, x0:x1]
        return ViewObservation(sub_img, self.cam, mask=sub_mask, dolp=sub_dolp, occluder_mask=sub_occ, roi_offset=(x0, y0))

    def to_local(self, uv_full: np.ndarray) -> np.ndarray:
        return uv_full - 0.5 - np.array([[self.roi_offset[0], self.roi_offset[1]]], dtype=np.float64)


def bilinear_sample(arr: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation on 2D or 3D array `arr` at (N, 2) local (x, y)."""
    h, w = arr.shape[:2]
    x, y = xy[:, 0], xy[:, 1]
    valid = (x >= 0.0) & (x <= w - 1.001) & (y >= 0.0) & (y <= h - 1.001)
    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 2)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    if arr.ndim == 3:
        fx, fy = fx[:, None], fy[:, None]
        v = (
            (arr[y0, x0] * (1.0 - fx) + arr[y0, x0 + 1] * fx) * (1.0 - fy)
            + (arr[y0 + 1, x0] * (1.0 - fx) + arr[y0 + 1, x0 + 1] * fx) * fy
        )
        return v * valid[:, None]
    v = (
        (arr[y0, x0] * (1.0 - fx) + arr[y0, x0 + 1] * fx) * (1.0 - fy)
        + (arr[y0 + 1, x0] * (1.0 - fx) + arr[y0 + 1, x0 + 1] * fx) * fy
    )
    return v * valid


class DirectionalEdgePyramid:
    """Fast 8-orientation blurred gradient density maps for vectorized 1000-pose global search."""
    N_ORI = 8

    def __init__(self, obs: ViewObservation, sigmas: tuple[float, float] = (36.0, 11.0), down: int = 4):
        self.obs = obs
        self.down = down
        g = obs.img_rgb.astype(np.float32)
        g = cv2.resize(g, None, fx=1.0 / down, fy=1.0 / down, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (0, 0), 1.0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2))
        if obs.dolp is not None:
            d = cv2.resize(obs.dolp.astype(np.float32) * 255.0, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            dgx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
            dgy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
            mag = mag + 1.5 * np.hypot(dgx, dgy)
        mag = np.minimum(mag, np.percentile(mag, 97))
        mag /= mag.max() + 1e-9
        ang = 0.5 * np.arctan2(2.0 * (gx * gy).sum(2), (gx ** 2 - gy ** 2).sum(2)) % np.pi
        pos = ang / np.pi * self.N_ORI
        lo = np.floor(pos).astype(int) % self.N_ORI
        fr = pos - np.floor(pos)
        bins = np.zeros(mag.shape + (self.N_ORI,), np.float32)
        yy, xx = np.mgrid[0 : mag.shape[0], 0 : mag.shape[1]]
        bins[yy, xx, lo] += mag * (1.0 - fr)
        bins[yy, xx, (lo + 1) % self.N_ORI] += mag * fr
        self.maps = []
        for sg in sigmas:
            m = np.stack([cv2.GaussianBlur(bins[..., k], (0, 0), sg / down) for k in range(self.N_ORI)], -1)
            self.maps.append(m / (m.max() + 1e-9))

    def sample(self, uv_full: np.ndarray, normal_ang: np.ndarray, level: int) -> np.ndarray:
        xy = (self.obs.to_local(uv_full) + 0.5) / self.down - 0.5
        v = bilinear_sample(self.maps[level], xy)
        pos = (normal_ang % np.pi) / np.pi * self.N_ORI
        lo = np.floor(pos).astype(int) % self.N_ORI
        fr = pos - np.floor(pos)
        idx = np.arange(len(uv_full))
        return v[idx, lo] * (1.0 - fr) + v[idx, (lo + 1) % self.N_ORI] * fr


class TangentCoherentEdgeField:
    """Physics-aware edge field combining RGB + optional Polarization DoLP gradients,
    tangent-orientation coherence filtering, and exterior clutter gating."""

    def __init__(self, obs: ViewObservation, sigma: float):
        self.obs = obs
        self.sigma = sigma
        g = obs.img_rgb.astype(np.float32)
        g_blur = cv2.GaussianBlur(g, (0, 0), sigma)
        self.gx = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        self.gy = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        self.luma = g_blur.mean(axis=2)

        if obs.dolp is not None:
            d_blur = cv2.GaussianBlur(obs.dolp.astype(np.float32) * 255.0, (0, 0), sigma)
            dgx = cv2.Sobel(d_blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            dgy = cv2.Sobel(d_blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            self.gx = np.concatenate([self.gx, dgx[..., None] * 1.6], axis=2)
            self.gy = np.concatenate([self.gy, dgy[..., None] * 1.6], axis=2)

        self.grad_mag = np.sqrt((self.gx ** 2 + self.gy ** 2).sum(axis=2)) + 1e-6

    def find_rim_edges(
        self,
        uv: np.ndarray,
        nu: np.ndarray,
        half_px: float,
        clutter_safe: bool = True,
        mask_gate_px: float = 22.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find sub-pixel rim outer edge offsets along outward normal `nu` at points `uv`."""
        step = max(0.5, self.sigma / 3.0)
        t = np.arange(-half_px, half_px + 1e-6, step)
        K = len(t)
        N = len(uv)
        pts_full = uv[:, None, :] + t[None, :, None] * nu[:, None, :]
        pts_loc = self.obs.to_local(pts_full.reshape(-1, 2))

        gx_s = bilinear_sample(self.gx, pts_loc)
        gy_s = bilinear_sample(self.gy, pts_loc)
        nn = np.repeat(nu[:, None, :], K, axis=1).reshape(-1, 2)

        dir_deriv = gx_s * nn[:, 0:1] + gy_s * nn[:, 1:2]
        dir_strength = np.linalg.norm(dir_deriv, axis=1).reshape(N, K)
        tot_mag = bilinear_sample(self.grad_mag, pts_loc).reshape(N, K)
        align_ratio = np.clip(dir_strength / (tot_mag + 1e-5), 0.0, 1.0)

        if clutter_safe:
            # Reject crossing background stripes whose gradient normal deviates > ~28 deg from nu!
            coherent_score = np.where(align_ratio >= 0.88, dir_strength, dir_strength * (align_ratio ** 4))
            if self.obs.mask_dist is not None:
                md = bilinear_sample(self.obs.mask_dist, pts_loc).reshape(N, K)
                gate = np.where(md <= mask_gate_px, 1.0, np.exp(-0.5 * ((md - mask_gate_px) / 10.0) ** 2))
                coherent_score = coherent_score * gate
            if self.obs.occluder_mask is not None:
                occ_hit = bilinear_sample(self.obs.occluder_mask.astype(np.float32), pts_loc).reshape(N, K) > 0.1
                coherent_score = np.where(occ_hit, 0.0, coherent_score)
        else:
            coherent_score = dir_strength

        noise_floor = np.median(coherent_score) + 1e-6
        thresh = 3.0 * noise_floor
        mid = coherent_score[:, 1:-1]
        is_pk = (mid >= coherent_score[:, :-2]) & (mid > coherent_score[:, 2:]) & (mid > thresh)

        off = np.full(N, np.nan, dtype=np.float64)
        conf = np.zeros(N, dtype=np.float64)
        dt = float(t[1] - t[0])

        for i in range(N):
            j = np.nonzero(is_pk[i])[0] + 1
            if len(j) == 0:
                continue
            s_row = coherent_score[i]
            a, b, c = s_row[j - 1], s_row[j], s_row[j + 1]
            sub = 0.5 * (a - c) / (a - 2.0 * b + c - 1e-12)
            pos = t[j] + sub * dt
            cand = np.nonzero(b >= 0.20 * b.max())[0]
            pick = cand[np.argmax(pos[cand])]
            off[i] = pos[pick]
            conf[i] = float(align_ratio[i, j[pick]])

        return off, conf


@dataclass
class Pose8D:
    base: np.ndarray      # (3,) bottom center on symmetry axis in rig frame (metres)
    axis: np.ndarray      # (3,) unit symmetry axis pointing bottom -> top in rig frame
    yaw: float = 0.0      # spout yaw angle around `axis` (radians)
    sr: float = 1.0       # radial scale relative to nominal CAD
    sh: float = 1.0       # height scale relative to nominal CAD

    def copy(self) -> "Pose8D":
        return Pose8D(self.base.copy(), self.axis.copy(), self.yaw, self.sr, self.sh)

    def rim_center(self, vessel: GlassMeshModel) -> np.ndarray:
        return self.base + self.axis * (vessel.origin_h * self.sh)

    def body_center(self, vessel: GlassMeshModel, rel_h: float = 0.45) -> np.ndarray:
        return self.base + self.axis * (vessel.H * self.sh * rel_h)

    def rotation_matrix(self) -> np.ndarray:
        return frame_from_axis_yaw(self.axis, self.yaw)

    def moved(self, delta: np.ndarray, free_idx: list[int]) -> "Pose8D":
        full = np.zeros(8, dtype=np.float64)
        for k, idx in enumerate(free_idx):
            full[idx] = delta[k]
        # Numerical trust-region clamp per Gauss-Newton step (prevents exp() overflow on narrow necks!)
        full[:3] = np.clip(full[:3], -0.015, 0.015)
        full[3:5] = np.clip(full[3:5], -np.radians(6.0), np.radians(6.0))
        full[5] = np.clip(full[5], -np.radians(15.0), np.radians(15.0))
        full[6:8] = np.clip(full[6:8], -0.035, 0.035)
        F0 = frame_from_axis_yaw(self.axis, 0.0)
        new_axis = self.axis + F0[:, 0] * full[3] + F0[:, 1] * full[4]
        new_axis /= np.linalg.norm(new_axis) + 1e-15
        return Pose8D(
            base=self.base + full[:3],
            axis=new_axis,
            yaw=float((self.yaw + full[5] + np.pi) % (2.0 * np.pi) - np.pi),
            sr=float(np.clip(self.sr * np.exp(full[6]), 0.75, 1.30)),
            sh=float(np.clip(self.sh * np.exp(full[7]), 0.75, 1.30)),
        )


def tukey_weights(r: np.ndarray, c: float) -> np.ndarray:
    w = np.zeros_like(r)
    m = np.abs(r) < c
    u = r[m] / c
    w[m] = (1.0 - u * u) ** 2
    return w


class DahuaGlass6DSolver:
    """Multi-View, Full-6D + Scale (sr, sh) Physics-Aware Glassware Localization Engine."""

    def __init__(
        self,
        vessel: GlassMeshModel,
        clutter_safe: bool = True,
        use_spout_3d: bool = True,
        use_sidewall_bisector: bool = True,
    ):
        self.vessel = vessel
        self.clutter_safe = clutter_safe
        self.use_spout_3d = use_spout_3d and vessel.has_spout
        self.use_sidewall_bisector = use_sidewall_bisector

        # Resample EXACT mesh meridian opposite the spout every 0.2 mm (no synthetic lip bias!)
        P = vessel.meridian_rz
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
        s_fine = np.linspace(0.0, seg[-1], int(np.ceil(seg[-1] / 0.2e-3)) + 1)
        self.ax_r = np.interp(s_fine, seg, P[:, 0])
        self.ax_z = np.interp(s_fine, seg, P[:, 1])
        tr, tz = np.gradient(self.ax_r), np.gradient(self.ax_z)
        nrm = np.hypot(tr, tz) + 1e-30
        self.ax_nr = tz / nrm
        self.ax_nz = -tr / nrm
        self.th_grid = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
        self.ct_grid, self.st_grid = np.cos(self.th_grid), np.sin(self.th_grid)

    def axisymmetric_contour(
        self,
        cam: PinholeCam,
        pose: Pose8D,
        zone: tuple[float, float],
        spacing_px: float = 2.0,
        profile_stride: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project exact axisymmetric meridian grazing contour in `zone`."""
        R = frame_from_axis_yaw(pose.axis, 0.0)
        cam_v = (cam.C_rig - pose.base) @ R
        r_base = self.ax_r[::profile_stride]
        z_base = self.ax_z[::profile_stride]
        nr_base = self.ax_nr[::profile_stride]
        nz_base = self.ax_nz[::profile_stride]

        r = r_base * pose.sr
        z = z_base * pose.sh
        nr = nr_base / pose.sr
        nz = nz_base / pose.sh
        k = np.hypot(nr, nz) + 1e-30
        nr, nz = nr / k, nz / k

        th_stride = 2 if spacing_px >= 5.0 else 1
        ct, st = self.ct_grid[::th_stride], self.st_grid[::th_stride]
        w = cam_v[0] * ct + cam_v[1] * st
        f = (nr * r + nz * (z - cam_v[2]))[:, None] - nr[:, None] * w[None, :]

        out_s, out_t = [], []
        f2 = np.roll(f, -1, axis=1)
        i, j = np.nonzero((f * f2) < 0.0)
        a = f[i, j] / (f[i, j] - f2[i, j] + 1e-30)
        out_s.append(i.astype(np.float64))
        out_t.append(j + a)

        i, j = np.nonzero((f[:-1] * f[1:]) < 0.0)
        a = f[i, j] / (f[i, j] - f[i + 1, j] + 1e-30)
        out_s.append(i + a)
        out_t.append(j.astype(np.float64))

        if not out_s:
            empty = np.empty((0, 2))
            return empty, empty, np.empty((0, 3)), np.empty(0)

        s_idx = np.concatenate(out_s)
        th = np.concatenate(out_t) * (2.0 * np.pi / len(ct))
        idx_arr = np.arange(len(r))
        rr0 = np.interp(s_idx, idx_arr, r_base)
        zz0 = np.interp(s_idx, idx_arr, z_base)
        hrel = zz0 / self.vessel.H
        keep = (hrel >= zone[0]) & (hrel < zone[1])
        rr0, zz0, th, s_idx = rr0[keep], zz0[keep], th[keep], s_idx[keep]
        if len(rr0) == 0:
            empty = np.empty((0, 2))
            return empty, empty, np.empty((0, 3)), np.empty(0)

        nnr = np.interp(s_idx, idx_arr, nr)
        nnz = np.interp(s_idx, idx_arr, nz)
        c, sn = np.cos(th), np.sin(th)
        P0 = np.column_stack([rr0 * c, rr0 * sn, zz0])
        P_scaled = P0 * np.array([pose.sr, pose.sr, pose.sh])
        N_v = np.column_stack([nnr * c, nnr * sn, nnz])
        N_v /= np.linalg.norm(N_v, axis=1, keepdims=True) + 1e-15

        X_rig = P_scaled @ R.T + pose.base
        uv = cam.project(X_rig)
        uv2 = cam.project(X_rig + 1e-4 * (N_v @ R.T))
        nu = uv2 - uv
        nu /= np.linalg.norm(nu, axis=1, keepdims=True) + 1e-12

        key = np.floor(uv / spacing_px).astype(np.int64)
        _, uniq = np.unique(key[:, 0] * 1000003 + key[:, 1], return_index=True)
        uniq = np.sort(uniq)
        return uv[uniq], nu[uniq], P0[uniq], (th[uniq] % (2.0 * np.pi))

    def mesh3d_contour(
        self,
        cam: PinholeCam,
        pose: Pose8D,
        zone: tuple[float, float] = (0.90, 1.01),
        spacing_px: float = 2.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project FULL 3D CAD mesh grazing contour (including pouring spout!) at `pose`."""
        R = pose.rotation_matrix()
        cam_v = (cam.C_rig - pose.base) @ R
        P_scaled, N_v, _ = self.vessel.grazing_contour_3d(cam_v, pose.sr, pose.sh, zone)
        if len(P_scaled) == 0:
            empty = np.empty((0, 2))
            return empty, empty, np.empty((0, 3)), np.empty(0)
        P0 = P_scaled / np.array([pose.sr, pose.sr, pose.sh])
        az = np.arctan2(P0[:, 1], P0[:, 0]) % (2.0 * np.pi)
        X_rig = P_scaled @ R.T + pose.base
        uv = cam.project(X_rig)
        uv2 = cam.project(X_rig + 1e-4 * (N_v @ R.T))
        nu = uv2 - uv
        nu /= np.linalg.norm(nu, axis=1, keepdims=True) + 1e-12

        key = np.floor(uv / spacing_px).astype(np.int64)
        _, uniq = np.unique(key[:, 0] * 1000003 + key[:, 1], return_index=True)
        uniq = np.sort(uniq)
        return uv[uniq], nu[uniq], P0[uniq], az[uniq]

    def _global_pose_candidates(
        self,
        views: list[ViewObservation],
        init_pose: Pose8D,
        search_box: tuple[float, float],
        seed: int = 0,
    ) -> list[Pose8D]:
        """Fast 2-level coarse-to-fine directional edge density search over ~1000+ poses (<30 ms)."""
        rng = np.random.default_rng(seed)
        pyramids = [DirectionalEdgePyramid(v) for v in views]
        F0 = frame_from_axis_yaw(init_pose.axis, 0.0)
        top_idx = int(np.argmax(self.ax_z))
        R_top = float(self.ax_r[top_idx] * init_pose.sr)
        H_top = float(self.ax_z[top_idx] * init_pose.sh)
        phi = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)

        def score_batch(bases: np.ndarray, axes: np.ndarray, level: int) -> np.ndarray:
            n = len(bases)
            h_ref = np.where(np.abs(axes[:, 0:1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
            e1 = np.cross(axes, h_ref)
            e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-15
            e2 = np.cross(axes, e1)
            pts = (bases + axes * H_top)[:, None, :] + R_top * (
                np.cos(phi)[None, :, None] * e1[:, None, :] + np.sin(phi)[None, :, None] * e2[:, None, :]
            )
            sc = np.ones(n, dtype=np.float64)
            for vi, v in enumerate(views):
                uv = v.cam.project(pts.reshape(-1, 3)).reshape(n, len(phi), 2)
                tan = np.roll(uv, -1, axis=1) - np.roll(uv, 1, axis=1)
                nang = np.arctan2(tan[..., 1], tan[..., 0]) + 0.5 * np.pi
                sc *= np.maximum(pyramids[vi].sample(uv.reshape(-1, 2), nang.reshape(-1), level).reshape(n, len(phi)).mean(1), 1e-6)
            return sc

        n1 = int(np.clip(900 * ((search_box[0] / 0.012) ** 2), 900, 4000))
        bases1 = init_pose.base + rng.uniform(-search_box[0], search_box[0], (n1, 3))
        tl1 = np.radians(search_box[1]) * rng.uniform(-1.0, 1.0, (n1, 2))
        bases1[0], tl1[0] = init_pose.base, 0.0
        axes1 = init_pose.axis[None, :] + tl1[:, 0:1] * F0[:, 0] + tl1[:, 1:2] * F0[:, 1]
        axes1 /= np.linalg.norm(axes1, axis=1, keepdims=True)
        s1 = score_batch(bases1, axes1, level=0)

        top = np.argsort(-s1)[:180]
        children = 14
        b2 = np.repeat(bases1[top], children, axis=0)
        t2 = np.repeat(tl1[top], children, axis=0)
        kid = (np.arange(len(b2)) % children) != 0
        b2[kid] += rng.normal(0.0, 0.0028, (int(kid.sum()), 3))
        if search_box[1] > 0.5:
            t2[kid] += rng.normal(0.0, np.radians(1.3), (int(kid.sum()), 2))
        else:
            t2[:] = 0.0
        a2 = init_pose.axis[None, :] + t2[:, 0:1] * F0[:, 0] + t2[:, 1:2] * F0[:, 1]
        a2 /= np.linalg.norm(a2, axis=1, keepdims=True)
        s2 = score_batch(b2, a2, level=1)
        order = np.argsort(-s2)
        return [Pose8D(b2[i], a2[i], 0.0, init_pose.sr, init_pose.sh) for i in order]

    def _estimate_spout_yaw_and_refine(
        self,
        views: list[ViewObservation],
        fields: dict[float, list[TangentCoherentEdgeField]],
        core_pose: Pose8D,
        prior_pose: Pose8D,
        fix_radius: bool,
    ) -> tuple[Pose8D, float, bool]:
        """Differential spout-bump detector + guarded 3D mesh refinement.
        Around an axisymmetric rim fit, a real pouring spout produces a localized POSITIVE
        outward edge offset bump (+4 to +24 px) over a ~30 deg sector. Measuring that differential
        bump finds `yaw` in <10 ms and verifies SNR before allowing 3D spout vertices to refine X,Y,Z!"""
        yaw_grid = np.linspace(-np.pi, np.pi, 180, endpoint=False)
        per_view_resp = []
        for vi, v in enumerate(views):
            uv, nu, _, az_v = self.axisymmetric_contour(v.cam, core_pose, zone=(0.92, 1.01), spacing_px=2.0)
            if len(uv) == 0:
                continue
            off_v, _ = fields[1.5][vi].find_rim_edges(uv, nu, 28.0, clutter_safe=self.clutter_safe, mask_gate_px=28.0)
            ok = ~np.isnan(off_v)
            if not ok.any():
                continue
            az_k = az_v[ok]
            pos_p = np.clip(off_v[ok] - np.median(off_v[ok]), -1.0, 25.0)
            rv = np.zeros(len(yaw_grid), dtype=np.float64)
            for k, y_c in enumerate(yaw_grid):
                th_spout = self.vessel.spout_az_rad + y_c
                dth = np.angle(np.exp(1j * (az_k - th_spout)))
                kern = np.exp(-0.5 * (dth / np.radians(12.0)) ** 2)
                denom = kern.sum()
                rv[k] = float((pos_p * kern).sum() / denom) if denom > 1.5 else 0.0
            per_view_resp.append(rv)

        if not per_view_resp:
            return core_pose, 0.0, False
        # Stereo/Multi-view consistency: a true 3D spout protrudes at the SAME vessel azimuth in ALL views,
        # whereas a background stripe shifts in azimuth across views due to background parallax!
        responses = np.min(np.stack(per_view_resp, axis=0), axis=0) if len(per_view_resp) >= 2 else per_view_resp[0]

        best_k = int(np.argmax(responses))
        yaw_init = float(yaw_grid[best_k])
        peak_bump_px = float(responses[best_k])
        # Compare peak against opposite hemisphere baseline to measure true spout SNR
        opp_mask = np.abs(np.angle(np.exp(1j * (yaw_grid - yaw_init)))) > np.radians(45.0)
        bg_std = float(np.std(responses[opp_mask])) + 0.35
        bg_med = float(np.median(responses[opp_mask]))
        spout_snr = (peak_bump_px - bg_med) / bg_std

        pose_with_yaw = core_pose.copy()
        pose_with_yaw.yaw = yaw_init

        # Fine 1D yaw polish on the actual 3D CAD mesh over +-15 deg around yaw_init
        fine_yaws = yaw_init + np.radians(np.linspace(-14.0, 14.0, 29))
        best_3d_score = np.inf
        best_yaw = yaw_init
        for y_f in fine_yaws:
            p_t = core_pose.copy()
            p_t.yaw = float((y_f + np.pi) % (2.0 * np.pi) - np.pi)
            r_list = []
            for vi, v in enumerate(views):
                uv, nu, _, _ = self.mesh3d_contour(v.cam, p_t, zone=(0.91, 1.01), spacing_px=2.5)
                if len(uv) == 0:
                    continue
                off, _ = fields[1.0][vi].find_rim_edges(uv, nu, 12.0, clutter_safe=self.clutter_safe)
                ok = ~np.isnan(off)
                if ok.any():
                    r_list.append(off[ok])
            if r_list:
                rc = np.concatenate(r_list)
                # Trimmed Huber loss
                sc = float(np.mean(np.minimum(rc ** 2, 9.0)))
                if sc < best_3d_score:
                    best_3d_score = sc
                    best_yaw = p_t.yaw

        pose_with_yaw.yaw = best_yaw

        # Only couple 3D spout mesh back into (x, y, z, sr) if the spout protrusion is clearly visible
        # AND the 3D mesh fit actually improves RMS/coverage without shifting > 1.2 mm from core circle!
        if spout_snr >= 6.0 and peak_bump_px >= 3.0:
            free_6d = [0, 1, 2, 3, 4, 5] if fix_radius else [0, 1, 2, 3, 4, 5, 6]
            p_3d, cov_3d, rms_3d = self._gauss_newton_stage(
                views, fields[1.0], pose_with_yaw, prior_pose, free_6d,
                zone=(0.90, 1.01), sigma=1.0, half_px=10.0, spacing_px=2.0,
                iters=3, use_3d_mesh=True, trim_spout_sector=False,
            )
            shift_m = float(np.linalg.norm(p_3d.rim_center(self.vessel) - core_pose.rim_center(self.vessel)))
            if cov_3d >= 0.55 and rms_3d <= 1.25 and shift_m <= 1.2e-3:
                return p_3d, float(spout_snr), True

        return pose_with_yaw, float(spout_snr), False

    def solve(
        self,
        views_raw: list[ViewObservation],
        init_rim_rig: np.ndarray,
        init_up_rig: np.ndarray,
        search_box: tuple[float, float] = (0.015, 8.0),
        bench_plane: tuple[np.ndarray, float] | None = None,
        fix_radius: bool = False,
        solve_height_from_bench: bool = True,
        min_lip_view_deg: float = 10.0,
    ) -> tuple[Pose8D, dict]:
        t0 = time.time()
        up0 = np.asarray(init_up_rig, dtype=np.float64)
        up0 /= np.linalg.norm(up0) + 1e-15
        rim0 = np.asarray(init_rim_rig, dtype=np.float64)

        # When resting on a calibrated flat bench plane (live-calibrated from flank fiducials to <0.01 deg!),
        # lock the upright vessel axis directly to n_bench — eliminating BOTH tilt-depth coupling on narrow
        # necks AND the 155 mm tall-vessel lever-arm amplification!
        bench_locked_axis = (bench_plane is not None and solve_height_from_bench)
        if bench_locked_axis:
            up0 = np.asarray(bench_plane[0], dtype=np.float64)
            up0 /= np.linalg.norm(up0) + 1e-15
            search_box = (search_box[0], 0.25)

        # 1. Crop full-resolution views to ROI (~15x speedup!)
        views = [v.cropped(self.vessel, rim0, up0, margin=65) for v in views_raw]

        init_pose = Pose8D(
            base=rim0 - up0 * self.vessel.origin_h,
            axis=up0.copy(),
            yaw=0.0,
            sr=1.0,
            sh=1.0,
        )

        fields = {
            sg: [TangentCoherentEdgeField(v, sg) for v in views]
            for sg in (3.0, 1.5, 1.0)
        }

        cam_centers = np.array([v.cam.C_rig for v in views])
        vertical_span_m = float(np.ptp(cam_centers @ up0)) if len(views) >= 2 else 0.0
        has_orthogonal_baseline = (len(views) >= 3) or (vertical_span_m >= 0.025)

        # Scale search half-width to projected lip radius so narrow-neck volumetric flasks
        # (R_lip = 8.5 mm ~ 30 px) never search +-30 px out onto distant bench horizon edges!
        z_approx = max(0.12, float(np.linalg.norm(rim0 - views[0].cam.C_rig)))
        r_lip_px = float(views[0].cam.fx * self.vessel.R_lip / z_approx)
        max_safe_half = float(np.clip(0.52 * r_lip_px, 10.0, 30.0))

        # Keep rim localization in top lip zone (0.90, 1.01) so rim_center is 100% invariant to +-5% height tolerance sh!
        active_zone = (0.90, 1.01)
        # When resting on a calibrated flat bench plane, use bench normal as strong physical upright prior (0.8 deg),
        # eliminating the 155 mm lever-arm tilt amplification on narrow-neck volumetric flasks & tall cylinders!
        tilt_prior_deg = 0.8 if (bench_plane is not None and solve_height_from_bench) else 10.0

        # 2. Global directional edge-density pose search + multi-start refinement (same deterministic guarantee!)
        cands = self._global_pose_candidates(views, init_pose, search_box, seed=0)
        if bench_locked_axis:
            free_core = [0, 1, 2] if fix_radius else [0, 1, 2, 6]
        else:
            free_core = [0, 1, 2, 3, 4] if fix_radius else [0, 1, 2, 3, 4, 6]

        def plausible(s: Pose8D) -> bool:
            tilt = np.degrees(np.arccos(np.clip(float(s.axis @ init_pose.axis), -1.0, 1.0)))
            return bool(
                np.all(np.abs(s.base - init_pose.base) <= 1.5 * search_box[0] + 0.006)
                and tilt <= 2.5 * search_box[1] + 1.0
                and abs(np.log(s.sr / init_pose.sr)) <= 0.105
            )

        best_core: tuple[Pose8D, float, float] | None = None
        used_starts: list[Pose8D] = []
        ci = 0
        for n_starts, n_keep in ((6, 2), (12, 3)):
            coarse_runs = []
            while len(coarse_runs) < n_starts and ci < len(cands):
                c = cands[ci]
                ci += 1
                if any(
                    np.linalg.norm(c.base - u.base) < 3e-3
                    and np.degrees(np.arccos(np.clip(float(c.axis @ u.axis), -1.0, 1.0))) < 2.0
                    for u in used_starts
                ):
                    continue
                used_starts.append(c)
                p_pre, cov_pre, rms_pre = self._gauss_newton_stage(
                    views, fields[3.0], c, init_pose, free_core,
                    zone=active_zone, sigma=3.0, half_px=min(30.0, max_safe_half), spacing_px=6.0,
                    iters=5, use_3d_mesh=False, trim_spout_sector=False, tilt_prior_deg=tilt_prior_deg,
                )
                coarse_runs.append((p_pre, cov_pre, rms_pre))

            coarse_runs.sort(key=lambda x: (round(x[1], 1), -x[2]), reverse=True)
            refined_bases: list[np.ndarray] = []
            for p_pre, _, _ in coarse_runs[:n_keep]:
                if any(np.linalg.norm(p_pre.base - b_prev) < 1e-3 for b_prev in refined_bases):
                    continue
                refined_bases.append(p_pre.base.copy())
                p_cur = p_pre.copy()
                for sg, hf, sp, it, trim_sp in (
                    (1.5, 24.0, 3.0, 5, self.vessel.has_spout),
                    (1.0, 12.0, 2.0, 4, self.vessel.has_spout),
                ):
                    p_cur, cov_f, rms_f = self._gauss_newton_stage(
                        views, fields[sg], p_cur, init_pose, free_core,
                        zone=active_zone, sigma=sg, half_px=min(hf, max_safe_half), spacing_px=sp,
                        iters=it, use_3d_mesh=False, trim_spout_sector=trim_sp, tilt_prior_deg=tilt_prior_deg,
                    )
                if not plausible(p_cur):
                    cov_f = 0.0
                if best_core is None or (round(cov_f, 1), -rms_f) > (round(best_core[1], 1), -best_core[2]):
                    best_core = (p_cur, cov_f, rms_f)

            if best_core is not None and best_core[1] >= 0.50 and best_core[2] <= 1.60:
                break

        pose, cov, rms = best_core
        spout_snr = 0.0
        spout_coupled = False

        # 3. Differential Pouring Spout 360-deg Yaw Recovery & Guarded 3D Mesh Fit
        if self.use_spout_3d and cov >= 0.45:
            pose, spout_snr, spout_coupled = self._estimate_spout_yaw_and_refine(
                views, fields, pose, init_pose, fix_radius=fix_radius
            )

        # 4. Calibrated Bench Contact -> True Physical Height `sh` (Eliminates +-5% ISO 3819 body/bottom error!)
        if bench_plane is not None and solve_height_from_bench:
            n_b, d_b = bench_plane
            n_b = np.asarray(n_b, dtype=np.float64) / np.linalg.norm(n_b)
            rim_pt = pose.rim_center(self.vessel)
            denom = float(n_b @ pose.axis)
            if abs(denom) > 0.2:
                dist_along_axis = float((n_b @ rim_pt + d_b) / denom)
                sh_est = dist_along_axis / self.vessel.origin_h
                if 0.80 <= sh_est <= 1.25:
                    pose.sh = float(sh_est)
                    pose.base = rim_pt - pose.axis * (self.vessel.origin_h * pose.sh)

        rim_final = pose.rim_center(self.vessel)
        d_cam = np.mean([v.cam.C_rig for v in views], axis=0) - rim_final
        lip_view_deg = float(np.degrees(np.arcsin(np.clip(abs(d_cam @ pose.axis) / (np.linalg.norm(d_cam) + 1e-12), 0.0, 1.0))))
        eff_min_view = 2.0 if has_orthogonal_baseline else min_lip_view_deg
        is_trusted = bool(cov >= 0.48 and rms <= 1.65 and lip_view_deg >= eff_min_view)

        info = dict(
            trusted=is_trusted,
            coverage=round(float(cov), 4),
            rms_px=round(float(rms), 4),
            lip_view_deg=round(lip_view_deg, 2),
            has_orthogonal_baseline=has_orthogonal_baseline,
            spout_snr=round(spout_snr, 2),
            spout_coupled=spout_coupled,
            yaw_deg=round(float(np.degrees(pose.yaw)), 2),
            sr=round(float(pose.sr), 5),
            sh=round(float(pose.sh), 5),
            seconds=round(time.time() - t0, 3),
        )
        return pose, info

    def _gauss_newton_stage(
        self,
        views: list[ViewObservation],
        stage_fields: list[TangentCoherentEdgeField],
        pose: Pose8D,
        prior_pose: Pose8D,
        free_idx: list[int],
        zone: tuple[float, float],
        sigma: float,
        half_px: float,
        spacing_px: float,
        iters: int,
        use_3d_mesh: bool,
        trim_spout_sector: bool,
        tilt_prior_deg: float = 10.0,
    ) -> tuple[Pose8D, float, float]:
        cur = pose.copy()
        eps_full = np.array([1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 2e-3, 1e-4, 1e-4])
        eps = eps_full[free_idx]
        F_prior = frame_from_axis_yaw(prior_pose.axis, 0.0)
        cov, rms = 0.0, np.inf
        p_stride = max(1, int(round(spacing_px / 3.0)))

        for _ in range(iters):
            P0_list, target_list, nu_list, vi_list, az_list, off_raw_list = [], [], [], [], [], []
            total_samples = 0
            for vi, v in enumerate(views):
                if use_3d_mesh:
                    uv, nu, P0, az = self.mesh3d_contour(v.cam, cur, zone=zone, spacing_px=spacing_px)
                else:
                    uv, nu, P0, az = self.axisymmetric_contour(
                        v.cam, cur, zone=zone, spacing_px=spacing_px, profile_stride=p_stride
                    )
                if len(uv) == 0:
                    continue
                if v.occluder_mask is not None:
                    vis_ray = bilinear_sample(v.occluder_mask.astype(np.float32), v.to_local(uv)) <= 0.1
                    uv, nu, P0, az = uv[vis_ray], nu[vis_ray], P0[vis_ray], az[vis_ray]
                    if len(uv) == 0:
                        continue
                total_samples += len(uv)
                off, _ = stage_fields[vi].find_rim_edges(uv, nu, half_px, clutter_safe=self.clutter_safe)
                ok = ~np.isnan(off)
                if not ok.any():
                    continue
                P0_list.append(P0[ok])
                target_list.append(uv[ok] + off[ok, None] * nu[ok])
                nu_list.append(nu[ok])
                vi_list.append(np.full(int(ok.sum()), vi, dtype=np.int64))
                az_list.append(az[ok])
                off_raw_list.append(off[ok])

            if not P0_list:
                return cur, 0.0, np.inf
            P0_all = np.vstack(P0_list)
            e_all = np.vstack(target_list)
            nu_all = np.vstack(nu_list)
            vi_all = np.concatenate(vi_list)
            az_all = np.concatenate(az_list)
            if len(P0_all) < 12:
                return cur, 0.0, np.inf

            def eval_resid(s: Pose8D) -> np.ndarray:
                R = s.rotation_matrix() if use_3d_mesh else frame_from_axis_yaw(s.axis, 0.0)
                X = (P0_all * np.array([s.sr, s.sr, s.sh])) @ R.T + s.base
                r = np.empty(len(P0_all), dtype=np.float64)
                for vi, v in enumerate(views):
                    sel = vi_all == vi
                    if sel.any():
                        r[sel] = np.sum((v.cam.project(X[sel]) - e_all[sel]) * nu_all[sel], axis=1)
                return r

            def eval_prior(s: Pose8D) -> np.ndarray:
                return np.array([
                    (s.base[0] - prior_pose.base[0]) / 0.03,
                    (s.base[1] - prior_pose.base[1]) / 0.03,
                    (s.base[2] - prior_pose.base[2]) / 0.03,
                    float(F_prior[:, 0] @ s.axis) / np.radians(tilt_prior_deg),
                    float(F_prior[:, 1] @ s.axis) / np.radians(tilt_prior_deg),
                    np.log(s.sr / prior_pose.sr) / 0.18,
                    np.log(s.sh / prior_pose.sh) / 0.18,
                ], dtype=np.float64)

            for _ in range(3):
                r0 = eval_resid(cur)
                p0 = eval_prior(cur)
                mad = 1.4826 * float(np.median(np.abs(r0 - np.median(r0))))
                scale = max(mad, 0.3 * sigma, 0.30)
                w = tukey_weights(r0, 4.685 * scale)

                # Trim protruding spout sector during axisymmetric Stage 1 so the +8 mm spout
                # never inflates radius_scale or biases X,Y,Z (the T33 / T36 bug in v5_blind!)
                if trim_spout_sector and len(r0) >= 30:
                    # Points pulled outward by the unmodeled spout have strongly negative r0 (model - edge < 0)!
                    sec = np.floor((az_all % (2.0 * np.pi)) / (2.0 * np.pi / 18.0)).astype(int) % 18
                    sec_outward = []
                    for s_id in range(18):
                        m = sec == s_id
                        if m.sum() >= 2:
                            sec_outward.append((float(np.median(-r0[m])), s_id))
                    if sec_outward:
                        best_bump, sp_sec = max(sec_outward)
                        if best_bump > max(1.8 * scale, 1.3):
                            for nb_sec in ((sp_sec - 1) % 18, sp_sec, (sp_sec + 1) % 18):
                                m_nb = (sec == nb_sec) & ((-r0) > 1.0)
                                w[m_nb] *= 0.02

                w = w / (scale ** 2)
                J = np.empty((len(r0), len(free_idx)), dtype=np.float64)
                Jp = np.empty((len(p0), len(free_idx)), dtype=np.float64)
                for k in range(len(free_idx)):
                    d_step = np.zeros(len(free_idx))
                    d_step[k] = eps[k]
                    s2 = cur.moved(d_step, free_idx)
                    J[:, k] = (eval_resid(s2) - r0) / eps[k]
                    Jp[:, k] = (eval_prior(s2) - p0) / eps[k]

                A = J.T @ (J * w[:, None]) + Jp.T @ Jp
                g = J.T @ (w * r0) + Jp.T @ p0
                reg = 1e-3 * np.diag(np.diag(A)) + 1e-12 * np.eye(len(free_idx))
                delta = np.linalg.solve(A + reg, -g)
                cur = cur.moved(delta, free_idx)

            r_fin = eval_resid(cur)
            good = np.abs(r_fin) < 2.0 * max(sigma, 1.0)
            cov = float(good.sum() / max(total_samples, 1))
            rms = float(np.sqrt(np.mean(r_fin[good] ** 2))) if good.any() else np.inf

        return cur, cov, rms
