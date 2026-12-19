"""High-Fidelity Hardware, Optics, Sensor-Physics, and 6-DoF Closed-Loop Robot Testbed
for Head-to-Head Evaluation of Routes A / B / C (Task #Computer-Vision:#48).

Simulates the full end-to-end physical error chain WITHOUT idealized shortcuts:
1. Realistic Blown/Molded Glassware Non-Axisymmetric Manufacturing Deformations:
   - Global ISO 3819 scale tolerances (sr_true, sh_true ~ +-3.5%)
   - Elliptical ovality (m=2) + trilobular (m=3) rim/wall harmonic warp
   - Rim plane saddle wave, spout hand-forming angular skew, and inner/outer bore eccentricity
   - Solvers receive ONLY the ideal nominal CAD; ground truth is measured on the deformed mesh.
2. Close-Range Industrial Lens Optics (0.21 - 0.34 m working distance):
   - Mitsuba 3 `thinlens` physical entrance pupil depth-of-field defocus (F/3.2 visible, F/1.0 Ge LWIR)
   - Brown-Conrady barrel + tangential distortion, lateral R/B chromatic aberration, edge coma
   - Specular highlight charge blooming + residual imperfect factory lens undistortion mismatch.
3. Four Real Hardware Sensor Architectures at Native Datasheet Resolution:
   - Route A: 5MP RGB Stereo (Sony IMX250LQR 2448x2048 RGGB Bayer, 3.45um, 10.5ke- FWC, 2.3e- RN)
   - Route B: 5MP Polarization Stereo (Sony IMX250MZR 2448x2048 [90,45;135,0] wire-grid mosaic,
              Mitsuba polarized Stokes ray-tracing, 300:1 extinction, 42% transmission, 3.5% crosstalk)
   - Route C1 (LWIR-Only): Dual 640x512 Uncooled LWIR 8-14um (FLIR Boson 640 class, 12um pitch,
              9.1mm F/1.0 Ge lens, glass 100% opaque eps=0.92, 10um Airy diffraction, 50mK NETD + 25mK FPN)
   - Route C2 (Hybrid): 5MP RGB Stereo + Single 640x512 LWIR Opaque Mask/Meniscus Gate +
              Tool-Mounted Chromatic Confocal Probe (+-24 deg specular NA acceptance cone).
4. 6-DoF Articulated Robot Manipulator Kinematics & Closed-Loop Re-Rendered Servoing:
   - UR5e-class 6-joint DH nominal controller (`fk_nom`, `ik_nom`) vs perturbed physical arm (`fk_true`)
   - Joint encoder repeatability jitter, 0.35 deg + 1.15 mm hand-eye error, 0.10 deg stereo thermal
     vergence drift, and 0.89 mm disposable pipette-tip / gripper mounting runout.
"""
from __future__ import annotations
import os
import time
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
import trimesh

from mitsuba_lab import cam_to_world_from_rig
from solver import (
    DahuaGlass6DSolver,
    PinholeCam,
    Pose8D,
    ViewObservation,
    bilinear_sample,
    frame_from_axis_yaw,
    tukey_weights,
)
from vessels import GlassMeshModel


# =============================================================================
# 1. Realistic Non-Axisymmetric Glassware Manufacturing Deformation + Smooth Raycast
# =============================================================================

@dataclass
class DeformedGlassSpecimen:
    mesh_mm: trimesh.Trimesh
    sr_true: float
    sh_true: float
    ovality_mm: float
    rim_centroid_local_mm: np.ndarray    # (3,) true top lip crest centroid in deformed vessel mm
    grasp_centroid_local_mm: np.ndarray  # (3,) true 35%-height outer body centroid in deformed vessel mm
    bottom_z_local_mm: float             # lowest bottom contact z in deformed vessel mm
    spout_dir_local_xy: np.ndarray       # (2,) unit XY direction of deformed spout


def deform_vessel_realistic_mm(
    nom_mesh_mm: trimesh.Trimesh,
    nom_model: GlassMeshModel,
    rng: np.random.Generator,
    tol_scale: float = 1.0,
    asym_amp_mm: float = 0.42,
) -> DeformedGlassSpecimen:
    """Apply ISO 3819 global tolerance + local non-axisymmetric glass-blowing deformations
    (elliptical m=2 ovality, trilobular m=3 warp, rim saddle wave, spout skew, bore eccentricity)."""
    V0 = np.asarray(nom_mesh_mm.vertices, dtype=np.float64).copy()
    F = np.asarray(nom_mesh_mm.faces, dtype=np.int64)

    sr = float(1.0 + tol_scale * rng.uniform(-0.036, 0.036))
    sh = float(1.0 + tol_scale * rng.uniform(-0.038, 0.038))

    z_min0 = float(V0[:, 2].min())
    z_max0 = float(V0[:, 2].max())
    H0 = max(z_max0 - z_min0, 1.0)
    h_rel = np.clip((V0[:, 2] - z_min0) / H0, 0.0, 1.0)

    r0 = np.hypot(V0[:, 0], V0[:, 1])
    th0 = np.arctan2(V0[:, 1], V0[:, 0])

    # Harmonic blowing warp parameters (strongest toward open rim, zero at flat molded base)
    phi2 = float(rng.uniform(-np.pi, np.pi))
    phi3 = float(rng.uniform(-np.pi, np.pi))
    phi_z = float(rng.uniform(-np.pi, np.pi))
    a2 = float(asym_amp_mm * rng.uniform(0.75, 1.15))        # m=2 elliptical ovality radius amp (mm)
    a3 = float(asym_amp_mm * 0.42 * rng.uniform(0.7, 1.2))   # m=3 trilobular warp (mm)
    az_wave = float(asym_amp_mm * 0.38)                      # rim plane saddle height wave (mm)
    spout_skew_rad = float(np.radians(3.8 * asym_amp_mm / 0.42) * rng.uniform(-1.0, 1.0))
    ecc_xy = rng.normal(0.0, 0.18 * (asym_amp_mm / 0.42 + 1e-6), 2) if asym_amp_mm > 0 else np.zeros(2)

    # Identify inner-wall vertices (to add realistic inner-vs-outer wall thickness eccentricity!)
    z_m = (V0[:, 2] - z_min0) * 1e-3
    r_outer_nom_mm = np.interp(z_m, nom_model.z_prof, nom_model.r_prof) * 1e3
    is_inner = (r0 > 1.2) & (r0 < r_outer_nom_mm - 0.9) & (h_rel > 0.05) & (h_rel < 0.97)

    # Azimuthal twist near spout if vessel has a pouring spout
    th = th0.copy()
    if nom_model.has_spout and asym_amp_mm > 0:
        d_sp = np.angle(np.exp(1j * (th0 - nom_model.spout_az_rad)))
        sp_w = np.exp(-0.5 * (d_sp / np.radians(24.0)) ** 2) * (h_rel ** 2)
        th = th0 + spout_skew_rad * sp_w

    radial_warp = (h_rel ** 1.35) * (a2 * np.cos(2.0 * (th - phi2)) + a3 * np.cos(3.0 * (th - phi3)))
    # Keep axis center vertices (r0 ~ 0) smooth
    axis_gate = np.clip(r0 / 3.0, 0.0, 1.0)
    r_new = r0 * sr + radial_warp * axis_gate

    x_new = r_new * np.cos(th)
    y_new = r_new * np.sin(th)
    x_new[is_inner] += ecc_xy[0]
    y_new[is_inner] += ecc_xy[1]

    # Scale Z around top rim origin (z=0), plus rim saddle wave that vanishes at flat bottom contact!
    z_saddle = (h_rel ** 2) * az_wave * np.cos(2.0 * (th - phi_z)) * axis_gate
    z_new = V0[:, 2] * sh + z_saddle

    V_def = np.column_stack([x_new, y_new, z_new])
    def_mesh = trimesh.Trimesh(vertices=V_def, faces=F, process=True)
    trimesh.repair.fix_normals(def_mesh)

    # Compute TRUE physical target points directly on the deformed mesh!
    # 1. Rim crest centroid: azimuthally uniform mean of non-spout top lip crest ring
    z_bot_def = float(V_def[:, 2].min())
    z_top_def = float(V_def[:, 2].max())
    H_def = z_top_def - z_bot_def
    top_band = V_def[:, 2] > (z_top_def - 0.035 * H_def)
    V_top = V_def[top_band]
    th_top = np.arctan2(V_top[:, 1], V_top[:, 0])
    r_top = np.hypot(V_top[:, 0], V_top[:, 1])
    spout_idx = int(np.argmax(r_top))
    spout_az_def = float(th_top[spout_idx])
    spout_dir_xy = np.array([np.cos(spout_az_def), np.sin(spout_az_def)], dtype=np.float64)

    # Sample 36 azimuthal sectors around the lip crest (excluding +-28 deg spout protrusion if present)
    rim_ring_pts = []
    for k_s in range(36):
        az_c = -np.pi + (k_s + 0.5) * (2.0 * np.pi / 36.0)
        if nom_model.has_spout and abs(np.angle(np.exp(1j * (az_c - spout_az_def)))) < np.radians(28.0):
            continue
        in_sec = np.abs(np.angle(np.exp(1j * (th_top - az_c)))) <= (np.pi / 36.0 + 0.02)
        if in_sec.any():
            sub_v = V_top[in_sec]
            crest = sub_v[np.argmax(sub_v[:, 2])]
            rim_ring_pts.append(crest)
    rim_ring_arr = np.array(rim_ring_pts, dtype=np.float64)
    # Fit least-squares circle center in XY + mean crest Z so missing spout sector doesn't bias centroid!
    A_c = np.column_stack([2.0 * rim_ring_arr[:, 0], 2.0 * rim_ring_arr[:, 1], np.ones(len(rim_ring_arr))])
    b_c = rim_ring_arr[:, 0] ** 2 + rim_ring_arr[:, 1] ** 2
    cx_rim, cy_rim, _ = np.linalg.lstsq(A_c, b_c, rcond=None)[0]
    cz_rim = float(np.median(rim_ring_arr[:, 2]))
    rim_centroid_mm = np.array([cx_rim, cy_rim, cz_rim], dtype=np.float64)

    # 2. Body grasp centroid at 35% of true deformed physical height above bottom
    #    Use exact mesh-edge plane intersection z = z_grasp (works even on straight-wall meshes with no mid-wall vertices!)
    z_grasp = z_bot_def + 0.35 * H_def
    edges = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    z_e0 = V_def[edges[:, 0], 2] - z_grasp
    z_e1 = V_def[edges[:, 1], 2] - z_grasp
    cross = (z_e0 * z_e1) <= 0.0
    e_c = edges[cross]
    denom_z = (V_def[e_c[:, 1], 2] - V_def[e_c[:, 0], 2])
    alpha_z = np.where(np.abs(denom_z) > 1e-9, (z_grasp - V_def[e_c[:, 0], 2]) / np.where(np.abs(denom_z) > 1e-9, denom_z, 1.0), 0.5)
    Vg = V_def[e_c[:, 0]] + alpha_z[:, None] * (V_def[e_c[:, 1]] - V_def[e_c[:, 0]])
    rg = np.hypot(Vg[:, 0], Vg[:, 1])
    outer_g = Vg[rg >= np.percentile(rg, 52)]
    Ag = np.column_stack([2.0 * outer_g[:, 0], 2.0 * outer_g[:, 1], np.ones(len(outer_g))])
    bg = outer_g[:, 0] ** 2 + outer_g[:, 1] ** 2
    cx_g, cy_g, _ = np.linalg.lstsq(Ag, bg, rcond=None)[0]
    grasp_centroid_mm = np.array([cx_g, cy_g, z_grasp], dtype=np.float64)

    return DeformedGlassSpecimen(
        mesh_mm=def_mesh,
        sr_true=round(sr, 5),
        sh_true=round(sh, 5),
        ovality_mm=round(2.0 * a2, 4),
        rim_centroid_local_mm=rim_centroid_mm,
        grasp_centroid_local_mm=grasp_centroid_mm,
        bottom_z_local_mm=z_bot_def,
        spout_dir_local_xy=spout_dir_xy,
    )


def raycast_smooth_mesh_mm(
    mesh_mm: trimesh.Trimesh,
    ray_origins_mm: np.ndarray,
    ray_dirs_unit: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dependency-free vectorized Möller-Trumbore first-surface ray-triangle intersection
    with barycentric smooth vertex-normal interpolation (essential for specular confocal NA checks!).
    Returns (valid_mask [M], hit_pts_mm [M, 3], smooth_normals [M, 3])."""
    V = np.asarray(mesh_mm.vertices, dtype=np.float64)
    F = np.asarray(mesh_mm.faces, dtype=np.int64)
    VN = np.asarray(mesh_mm.vertex_normals, dtype=np.float64)

    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    M = len(ray_origins_mm)
    valid = np.zeros(M, dtype=bool)
    hit_pts = np.zeros((M, 3), dtype=np.float64)
    hit_nrm = np.zeros((M, 3), dtype=np.float64)

    for i in range(M):
        orig = ray_origins_mm[i]
        d = ray_dirs_unit[i]
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        mask = np.abs(a) > 1e-9
        if not mask.any():
            continue
        f_inv = 1.0 / a[mask]
        s = orig[None, :] - v0[mask]
        u = f_inv * np.einsum("ij,ij->i", s, h[mask])
        m_u = (u >= 0.0) & (u <= 1.0)
        if not m_u.any():
            continue
        idx1 = np.nonzero(mask)[0][m_u]
        f1 = f_inv[m_u]
        u1 = u[m_u]
        q = np.cross(s[m_u], e1[idx1])
        v = f1 * (q @ d)
        m_v = (v >= 0.0) & (u1 + v <= 1.0)
        if not m_v.any():
            continue
        idx2 = idx1[m_v]
        t = f1[m_v] * np.einsum("ij,ij->i", e2[idx2], q[m_v])
        pos_t = t > 1.0  # > 1 mm ahead of probe
        if not pos_t.any():
            continue
        idx3 = idx2[pos_t]
        t3 = t[pos_t]
        u3 = u1[m_v][pos_t]
        v3 = v[m_v][pos_t]
        best = int(np.argmin(t3))
        tri = idx3[best]
        ub, vb, tb = float(u3[best]), float(v3[best]), float(t3[best])
        wb = 1.0 - ub - vb
        n_interp = wb * VN[F[tri, 0]] + ub * VN[F[tri, 1]] + vb * VN[F[tri, 2]]
        n_interp /= np.linalg.norm(n_interp) + 1e-12
        valid[i] = True
        hit_pts[i] = orig + tb * d
        hit_nrm[i] = n_interp

    return valid, hit_pts, hit_nrm


# =============================================================================
# 2. Dual-Flank ChArUco Workstation Pad (Visible Ink + Etched LWIR Emissivity Foil)
# =============================================================================

class FlankCharucoWorkstationPad:
    """Preset-lab workstation pad (480 mm x 320 mm) with 124 mm wide neutral matte central corridor
    (|y_bench| < 62 mm) and large 20mm-square unique-ID ChArUco strips on left (DICT_4X4_250) and
    right (DICT_5X5_250) flanks (|y_bench| in [65, 125] mm), surviving close-range F/3.2 defocus."""

    PAD_W_PX = 2400
    PAD_H_PX = 1800
    HALF_X_MM = 240.0   # front-to-back [-240, +240] mm -> 480 mm
    HALF_Y_MM = 180.0   # left-to-right [-180, +180] mm -> 360 mm (exact 5.0 px / mm!)
    SQ_MM = 20.0        # 3 x 11 squares -> 60 mm wide x 220 mm long per flank (large 15mm markers!)
    MK_MM = 15.0

    def __init__(self, cache_dir: str):
        self.px_per_mm_x = self.PAD_W_PX / (2.0 * self.HALF_X_MM)  # 5.0 px/mm
        self.px_per_mm_y = self.PAD_H_PX / (2.0 * self.HALF_Y_MM)  # 5.0 px/mm

        self.dict_L = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_250)
        self.dict_R = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
        self.board_L = cv2.aruco.CharucoBoard((11, 3), self.SQ_MM * 1e-3, self.MK_MM * 1e-3, self.dict_L)
        self.board_R = cv2.aruco.CharucoBoard((11, 3), self.SQ_MM * 1e-3, self.MK_MM * 1e-3, self.dict_R)
        self.det_L = cv2.aruco.CharucoDetector(self.board_L)
        self.det_R = cv2.aruco.CharucoDetector(self.board_R)

        bw_px = int(round(11 * self.SQ_MM * self.px_per_mm_x))  # 1100 px (220 mm)
        bh_px = int(round(3 * self.SQ_MM * self.px_per_mm_y))   # 300 px (60 mm)
        self.bw_px, self.bh_px = bw_px, bh_px

        # Center X around vessel [-125, +95] mm
        self.col0 = int(round((-125.0 + self.HALF_X_MM) * self.px_per_mm_x))
        # Left flank y in [-140, -80] mm (clean stereo parallax clearance around central glassware!)
        self.row0_L = int(round((-140.0 + self.HALF_Y_MM) * self.px_per_mm_y))
        # Right flank y in [+80, +140] mm
        self.row0_R = int(round((+80.0 + self.HALF_Y_MM) * self.px_per_mm_y))

        self.rgb_tex_path = os.path.join(cache_dir, "charuco_flank_pad_rgb.png")
        self.pale_tex_path = os.path.join(cache_dir, "charuco_flank_pad_pale.png")
        self.lwir_tex_path = os.path.join(cache_dir, "charuco_flank_pad_lwir.png")
        self._build_textures()

    def _build_textures(self) -> None:
        pad_rgb = np.full((self.PAD_H_PX, self.PAD_W_PX, 3), [96, 108, 104], dtype=np.uint8)
        pad_pale = np.full((self.PAD_H_PX, self.PAD_W_PX, 3), [206, 208, 210], dtype=np.uint8)
        # High-emissivity warm matte pad (235) with low-emissivity anodized metal ChArUco foil flanks!
        pad_lwir = np.full((self.PAD_H_PX, self.PAD_W_PX, 3), [232, 232, 232], dtype=np.uint8)

        qz = 18  # 3.6 mm white quiet-zone border around each ChArUco strip
        for board, r0 in ((self.board_L, self.row0_L), (self.board_R, self.row0_R)):
            b_img = board.generateImage((self.bw_px, self.bh_px), marginSize=0)
            b_flip = b_img[::-1, :]  # Flip V to match Mitsuba rectangle right-handed UV!
            # Map [0, 255] to realistic matte ink [32, 232] (avoid unrealistically clipping 0/255)
            b_realistic = np.clip(32.0 + (b_flip.astype(np.float32) / 255.0) * 200.0, 0, 255).astype(np.uint8)
            for p_dst in (pad_rgb, pad_pale):
                p_dst[r0 - qz : r0 + self.bh_px + qz, self.col0 - qz : self.col0 + self.bw_px + qz] = 232
                p_dst[r0 : r0 + self.bh_px, self.col0 : self.col0 + self.bw_px] = np.repeat(b_realistic[:, :, None], 3, axis=2)

            b_thermal = np.clip(40.0 + (b_flip.astype(np.float32) / 255.0) * 192.0, 0, 255).astype(np.uint8)
            pad_lwir[r0 - qz : r0 + self.bh_px + qz, self.col0 - qz : self.col0 + self.bw_px + qz] = 232
            pad_lwir[r0 : r0 + self.bh_px, self.col0 : self.col0 + self.bw_px] = np.repeat(b_thermal[:, :, None], 3, axis=2)

        cv2.imwrite(self.rgb_tex_path, cv2.cvtColor(pad_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(self.pale_tex_path, cv2.cvtColor(pad_pale, cv2.COLOR_RGB2BGR))
        cv2.imwrite(self.lwir_tex_path, cv2.cvtColor(pad_lwir, cv2.COLOR_RGB2BGR))

    def detect_pad_corners_2d_3d(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Detect unique-ID ChArUco corners across BOTH flanks (fast 2x pyramid detect on 5MP
        followed by full-resolution sub-pixel cornerSubPix refinement!)."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
        H, W = gray.shape[:2]
        scale = 0.5 if W >= 2000 else 1.0
        gray_det = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.003)

        uv_list, xyz_list = [], []
        for det, board, r0 in ((self.det_L, self.board_L, self.row0_L), (self.det_R, self.board_R, self.row0_R)):
            cc, cids, _, _ = det.detectBoard(gray_det)
            if cids is None or len(cids) == 0:
                continue
            pts_full = (cc.reshape(-1, 1, 2).astype(np.float32)) / scale
            if scale < 1.0:
                pts_full = cv2.cornerSubPix(gray, pts_full, (5, 5), (-1, -1), crit)
            obj = board.getChessboardCorners()
            for i in range(len(cids)):
                cid = int(cids.ravel()[i])
                uv = pts_full[i].ravel().astype(np.float64) + 0.5
                col_tex = self.col0 + obj[cid, 0] * 1e3 * self.px_per_mm_x
                row_tex = r0 + (self.bh_px - obj[cid, 1] * 1e3 * self.px_per_mm_y)
                x_mm = (col_tex / self.PAD_W_PX * 2.0 - 1.0) * self.HALF_X_MM
                y_mm = (row_tex / self.PAD_H_PX * 2.0 - 1.0) * self.HALF_Y_MM
                uv_list.append(uv)
                xyz_list.append([x_mm * 1e-3, y_mm * 1e-3, 0.0])

        if not uv_list:
            return np.empty((0, 2)), np.empty((0, 3))
        return np.array(uv_list, dtype=np.float64), np.array(xyz_list, dtype=np.float64)

    def live_calibrate_stereo_and_bench(
        self,
        img_L: np.ndarray,
        img_R: np.ndarray,
        cam_L: PinholeCam,
        cam_R_nom: PinholeCam,
    ) -> dict:
        """Live per-frame PnP + stereo vergence self-calibration from unique-ID ChArUco flanks.
        Zero optical-flow ambiguity, immune to central glass refraction!"""
        uvL, xyzL = self.detect_pad_corners_2d_3d(img_L)
        uvR, xyzR = self.detect_pad_corners_2d_3d(img_R)
        if len(uvL) < 8:
            return dict(ok=False, n_corners_L=len(uvL), n_corners_R=len(uvR))

        K_L = np.array([[cam_L.fx, 0.0, cam_L.cx], [0.0, cam_L.fy, cam_L.cy], [0.0, 0.0, 1.0]])
        ok_pnp, rvec_L, tvec_L, inl = cv2.solvePnPRansac(
            xyzL, uvL, K_L, None, flags=cv2.SOLVEPNP_ITERATIVE, reprojectionError=1.8, confidence=0.999
        )
        if not ok_pnp or inl is None or len(inl) < 6:
            return dict(ok=False, n_corners_L=len(uvL), n_corners_R=len(uvR))
        idx_in = inl.ravel()
        rvec_L, tvec_L = cv2.solvePnPRefineLM(xyzL[idx_in], uvL[idx_in], K_L, None, rvec_L, tvec_L)
        R_pad_to_camL, _ = cv2.Rodrigues(rvec_L)
        t_pad_to_camL = tvec_L.ravel()

        # Transform pad 3D points & bench plane into rig frame via cam_L:
        # X_camL = R_rig_to_camL @ (X_rig - C_L) => X_rig = C_L + R_rig_to_camL^T @ X_camL
        R_cL2rig = cam_L.R_rig_to_cam.T
        n_bench_camL = R_pad_to_camL[:, 2]  # local +Z of pad points UP along vessel axis!
        if n_bench_camL[1] > 0:
            n_bench_camL = -n_bench_camL
        n_bench_rig = R_cL2rig @ n_bench_camL
        n_bench_rig /= np.linalg.norm(n_bench_rig)
        p0_rig = cam_L.C_rig + R_cL2rig @ t_pad_to_camL
        d_bench_rig = -float(n_bench_rig @ p0_rig)

        # Match shared unique 3D ChArUco corners in Right view to lock stereo vergence drift (wx, wy, wz)!
        cam_R_cal = cam_R_nom
        drift_est_deg = np.zeros(3)
        if len(uvR) >= 6:
            # Since xyzR are exact metric coordinates on the SAME rigid pad, we already know
            # their 3D position in rig frame from Left PnP: X_rig = C_L + R_cL2rig @ (R_pad_to_camL @ xyzR + t_pad_to_camL)!
            X_R_in_camL = (xyzR @ R_pad_to_camL.T) + t_pad_to_camL[None, :]
            X_R_in_rig = cam_L.C_rig[None, :] + (X_R_in_camL @ R_cL2rig.T)

            def resid_R(w: np.ndarray) -> np.ndarray:
                dR, _ = cv2.Rodrigues(w)
                R_R = dR @ cam_R_nom.R_rig_to_cam
                Xc = (X_R_in_rig - cam_R_nom.C_rig[None, :]) @ R_R.T
                z = np.maximum(Xc[:, 2], 1e-5)
                u_p = cam_R_nom.cx + cam_R_nom.fx * Xc[:, 0] / z
                v_p = cam_R_nom.cy + cam_R_nom.fy * Xc[:, 1] / z
                return np.concatenate([u_p - uvR[:, 0], v_p - uvR[:, 1]])

            sol = least_squares(resid_R, np.zeros(3), loss="huber", f_scale=0.5)
            dR, _ = cv2.Rodrigues(sol.x)
            cam_R_cal = PinholeCam(
                cam_R_nom.fx, cam_R_nom.fy, cam_R_nom.cx, cam_R_nom.cy,
                dR @ cam_R_nom.R_rig_to_cam, cam_R_nom.C_rig.copy(),
            )
            drift_est_deg = np.degrees(sol.x)

        return dict(
            ok=True,
            cam_R_calibrated=cam_R_cal,
            n_bench=n_bench_rig,
            d_bench=d_bench_rig,
            R_pad_to_rig=R_cL2rig @ R_pad_to_camL,
            t_pad_to_rig=p0_rig,
            n_corners_L=len(uvL),
            n_corners_R=len(uvR),
            vergence_est_deg=drift_est_deg,
        )

    def calibrate_single_view_from_pad(
        self,
        img_V: np.ndarray,
        cam_V_nom: PinholeCam,
        R_pad_to_rig: np.ndarray,
        t_pad_to_rig: np.ndarray,
    ) -> PinholeCam:
        """Lock exact 6-DoF camera extrinsic of the wrist-moved 3rd view `V` against the ChArUco pad
        (eliminating robot wrist move kinematic error when pad flanks are visible!)."""
        uvV, xyzV = self.detect_pad_corners_2d_3d(img_V)
        if len(uvV) < 8:
            return cam_V_nom
        X_rig = (xyzV @ R_pad_to_rig.T) + t_pad_to_rig[None, :]
        K_V = np.array([[cam_V_nom.fx, 0.0, cam_V_nom.cx], [0.0, cam_V_nom.fy, cam_V_nom.cy], [0.0, 0.0, 1.0]])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(X_rig, uvV, K_V, None, reprojectionError=1.8)
        if not ok or inl is None or len(inl) < 6:
            return cam_V_nom
        rvec, tvec = cv2.solvePnPRefineLM(X_rig[inl.ravel()], uvV[inl.ravel()], K_V, None, rvec, tvec)
        R_rig_to_V, _ = cv2.Rodrigues(rvec)
        # X_cam = R @ X_rig + t = R @ (X_rig - C_rig) => C_rig = -R^T @ t
        C_V_rig = -(R_rig_to_V.T @ tvec.ravel())
        return PinholeCam(cam_V_nom.fx, cam_V_nom.fy, cam_V_nom.cx, cam_V_nom.cy, R_rig_to_V, C_V_rig)


# =============================================================================
# 3. Close-Range Industrial Lens Distortion + Physical Sensor Pipelines (A / B / C)
# =============================================================================

class IndustrialSensorSimulator:
    """Applies true close-range lens distortion, lateral chromatic aberration, edge coma,
    highlight charge blooming, sensor mosaic physics, shot/read/NETD noise, and imperfect
    factory calibration undistortion."""

    def __init__(self, aberration_scale: float = 1.0):
        self.aberration_scale = aberration_scale
        self._warp_cache: dict[tuple, tuple] = {}

    def _get_distortion_maps(self, W: int, H: int, fx: float, is_lwir: bool = False) -> tuple:
        key = (W, H, round(fx, 2), is_lwir, round(self.aberration_scale, 4))
        if key in self._warp_cache:
            return self._warp_cache[key]

        cx, cy = W * 0.5, H * 0.5
        K_true = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

        if is_lwir:
            dist_true = np.array([-0.155, 0.042, 3.8e-4, -3.2e-4, 0.0])
            res = self.aberration_scale * np.array([-0.0065, 0.0025, 1.8e-4, -1.6e-4, 0.0])
            dcx, dcy = self.aberration_scale * 0.35, -self.aberration_scale * 0.30
        else:
            dist_true = np.array([-0.138, 0.036, 3.6e-4, -2.9e-4, 0.0])
            res = self.aberration_scale * np.array([-0.0052, 0.0022, 1.5e-4, -1.3e-4, 0.0])
            dcx, dcy = self.aberration_scale * 0.65, -self.aberration_scale * 0.50

        dist_cal = dist_true - res
        K_cal = np.array([[fx, 0.0, cx + dcx], [0.0, fx, cy + dcy], [0.0, 0.0, 1.0]], dtype=np.float64)

        # 1) Forward distortion map: for each distorted pixel (u_d, v_d), find ideal pinhole pixel (u_p, v_p)!
        #    Note: cv2.undistortPoints maps distorted -> normalized ideal, which is the EXACT inverse lookup
        #    needed by cv2.remap(pinhole_img, map_fwd_x, map_fwd_y) to synthesize a distorted sensor image!
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        pts_d = np.column_stack([xx.ravel(), yy.ravel()]).reshape(-1, 1, 2)
        pts_norm = cv2.undistortPoints(pts_d, K_true, dist_true, P=K_true).reshape(H, W, 2)
        map_fwd_x = pts_norm[..., 0].astype(np.float32)
        map_fwd_y = pts_norm[..., 1].astype(np.float32)

        # Lateral chromatic aberration radial scale on R (+0.38 px at corner) and B (-0.32 px at corner)
        dx_c = (map_fwd_x - cx)
        dy_c = (map_fwd_y - cy)
        r_max = float(np.hypot(cx, cy))
        ca_r = 1.0 + (0.42 * self.aberration_scale / r_max) * (np.hypot(dx_c, dy_c) / r_max)
        ca_b = 1.0 - (0.35 * self.aberration_scale / r_max) * (np.hypot(dx_c, dy_c) / r_max)
        map_fwd_rx = (cx + dx_c * ca_r).astype(np.float32)
        map_fwd_ry = (cy + dy_c * ca_r).astype(np.float32)
        map_fwd_bx = (cx + dx_c * ca_b).astype(np.float32)
        map_fwd_by = (cy + dy_c * ca_b).astype(np.float32)

        # Edge field-curvature / coma blur weight (0 at center, 1 at corners)
        edge_w = np.clip((np.hypot(xx - cx, yy - cy) / r_max) ** 2.2, 0.0, 1.0).astype(np.float32)

        # 2) Factory calibration undistortion map: maps imperfect calibrated undistorted grid -> distorted image
        map_und_x, map_und_y = cv2.initUndistortRectifyMap(
            K_cal, dist_cal, None, K_true, (W, H), cv2.CV_32FC1
        )

        out = (
            map_fwd_x, map_fwd_y,
            map_fwd_rx, map_fwd_ry,
            map_fwd_bx, map_fwd_by,
            edge_w,
            map_und_x, map_und_y,
        )
        self._warp_cache[key] = out
        return out

    @staticmethod
    def _apply_blooming(e_img: np.ndarray, full_well: float, strength: float) -> np.ndarray:
        """Simulate CMOS highlight charge blooming / halation around specular over-exposures."""
        if strength <= 0.0:
            return np.minimum(e_img, full_well)
        excess = np.maximum(0.0, e_img - full_well * 0.96)
        if float(excess.max()) <= 0.0:
            return np.minimum(e_img, full_well)
        # Vertical column charge spill + isotropic halation skirt
        spill_v = cv2.GaussianBlur(excess, (3, 25), sigmaX=0.8, sigmaY=6.5)
        spill_iso = cv2.GaussianBlur(excess, (15, 15), sigmaX=3.2, sigmaY=3.2)
        return np.minimum(e_img + strength * (0.65 * spill_v + 0.35 * spill_iso), full_well)

    def process_imx250_rgb_5mp(
        self,
        linear_rgb: np.ndarray,
        fx: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Route A physical sensor pipeline: 2448x2048 RGGB Bayer CMOS (Sony IMX250LQR)."""
        H, W = linear_rgb.shape[:2]
        (mfx, mfy, mfrx, mfry, mfbx, mfby, edge_w, mux, muy) = self._get_distortion_maps(W, H, fx, is_lwir=False)

        # 1. Forward lens distortion + lateral R/B chromatic aberration
        r_d = cv2.remap(linear_rgb[..., 0], mfrx, mfry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        g_d = cv2.remap(linear_rgb[..., 1], mfx, mfy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        b_d = cv2.remap(linear_rgb[..., 2], mfbx, mfby, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        dist_rgb = np.stack([r_d, g_d, b_d], axis=-1)

        # Close-range peripheral coma / field curvature blur near FOV borders
        if self.aberration_scale > 0:
            blur_edge = cv2.GaussianBlur(dist_rgb, (0, 0), 0.85 * self.aberration_scale)
            dist_rgb = dist_rgb * (1.0 - edge_w[..., None]) + blur_edge * edge_w[..., None]

        # 2. Sample physical RGGB Bayer mosaic (2448 x 2048)
        bayer = np.empty((H, W), dtype=np.float32)
        bayer[0::2, 0::2] = dist_rgb[0::2, 0::2, 0]  # R
        bayer[0::2, 1::2] = dist_rgb[0::2, 1::2, 1]  # Gr
        bayer[1::2, 0::2] = dist_rgb[1::2, 0::2, 1]  # Gb
        bayer[1::2, 1::2] = dist_rgb[1::2, 1::2, 2]  # B

        # 3. Photoelectrons (10,500 e- full well), highlight blooming, shot + 2.3 e- read noise
        fwc = 10500.0
        e_sig = np.maximum(bayer, 0.0) * fwc
        e_bloom = np.clip(self._apply_blooming(e_sig, fwc, strength=0.35 * max(self.aberration_scale, 0.2)), 0.0, fwc * 1.2)
        shot_plus_read_std = np.sqrt(e_bloom + 2.3 ** 2)
        e_noisy = e_bloom + shot_plus_read_std * rng.standard_normal((H, W), dtype=np.float32)
        dn12 = np.clip(np.round(e_noisy / fwc * 4095.0), 0, 4095)

        # sRGB gamma LUT BEFORE 8-bit ISP Bayer demosaicing (standard industrial camera ISP)
        bayer_u8 = np.clip(np.power(dn12 / 4095.0, 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        # Note: OpenCV naming convention: RGGB top-left R corresponds to COLOR_BayerBG2RGB_EA!
        rgb_demosaic = cv2.cvtColor(bayer_u8, cv2.COLOR_BayerBG2RGB_EA)

        # 4. Imperfect factory calibration undistortion
        rgb_undist = cv2.remap(rgb_demosaic, mux, muy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return rgb_undist

    def process_imx250mzr_pol_5mp(
        self,
        stokes_arr: np.ndarray,
        fx: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Route B physical sensor pipeline: 2448x2048 wire-grid micro-polarizer mosaic (Sony IMX250MZR).
        Returns (s0_rgb_u8 [H,W,3], dolp_clean [H,W] float32) after imperfect lens undistortion."""
        H, W = stokes_arr.shape[:2]
        S0 = stokes_arr[..., 1] if stokes_arr.shape[-1] >= 10 else stokes_arr[..., 0]
        S1 = stokes_arr[..., 4] if stokes_arr.shape[-1] >= 10 else stokes_arr[..., 1]
        S2 = stokes_arr[..., 7] if stokes_arr.shape[-1] >= 10 else stokes_arr[..., 2]

        (mfx, mfy, _, _, _, _, edge_w, mux, muy) = self._get_distortion_maps(W, H, fx, is_lwir=False)
        S0_d = cv2.remap(S0, mfx, mfy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        S1_d = cv2.remap(S1, mfx, mfy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        S2_d = cv2.remap(S2, mfx, mfy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

        if self.aberration_scale > 0:
            for arr_s in (S0_d, S1_d, S2_d):
                bl = cv2.GaussianBlur(arr_s, (0, 0), 0.80 * self.aberration_scale)
                arr_s[:] = arr_s * (1.0 - edge_w) + bl * edge_w

        # 1. Sample 2x2 wire-grid micro-polarizer array [90, 45; 135, 0] with ER=300:1 & T_pol=0.42
        eta = (300.0 - 1.0) / (300.0 + 1.0)
        c2 = np.zeros((H, W), dtype=np.float32)
        s2 = np.zeros((H, W), dtype=np.float32)
        c2[0::2, 0::2] = -1.0  # 90 deg
        s2[0::2, 1::2] = +1.0  # 45 deg
        s2[1::2, 0::2] = -1.0  # 135 deg
        c2[1::2, 1::2] = +1.0  # 0 deg

        # Wire-grid polarizer transmits ~42% of incident unpolarized photons at equal exposure time
        mosaic = 0.42 * (S0_d + eta * (S1_d * c2 + S2_d * s2))

        # 3.5% optical crosstalk across neighboring 3.45um micro-polarizer pixels
        k_ct = np.array([[0.0035, 0.0052, 0.0035], [0.0052, 0.9652, 0.0052], [0.0035, 0.0052, 0.0035]], np.float32)
        mosaic = cv2.filter2D(mosaic, -1, k_ct)

        fwc = 10500.0
        e_sig = np.maximum(mosaic, 0.0) * fwc
        e_bloom = np.clip(self._apply_blooming(e_sig, fwc, strength=0.28 * max(self.aberration_scale, 0.2)), 0.0, fwc * 1.2)
        shot_plus_read_std = np.sqrt(e_bloom + 2.3 ** 2)
        e_noisy = e_bloom + shot_plus_read_std * rng.standard_normal((H, W), dtype=np.float32)
        dn = np.clip(np.round(e_noisy / fwc * 4095.0), 0, 4095) / 4095.0

        # 2. Sub-pixel phase-aligned bilinear polarization demosaicing to (H, W)
        ker = np.array([0.5, 1.0, 0.5], dtype=np.float32)

        def demosaic_sub(dy: int, dx: int) -> np.ndarray:
            z = np.zeros((H, W), dtype=np.float32)
            z[dy::2, dx::2] = dn[dy::2, dx::2]
            return cv2.sepFilter2D(z, cv2.CV_32F, ker, ker, borderType=cv2.BORDER_REFLECT_101)

        I90 = demosaic_sub(0, 0)
        I45 = demosaic_sub(0, 1)
        I135 = demosaic_sub(1, 0)
        I0 = demosaic_sub(1, 1)

        S0_hat = 0.5 * (I0 + I90 + I45 + I135)
        S1_hat = I0 - I90
        S2_hat = I45 - I135

        # Pre-smooth signed (S1_hat, S2_hat, S0_hat) with sigma=1.1 px BEFORE nonlinear hypot()
        # to suppress Rice/Rayleigh positive shot-noise floor and 2x2 IFOV Nyquist zippering!
        S0_sm = cv2.GaussianBlur(S0_hat, (0, 0), 1.1)
        S1_sm = cv2.GaussianBlur(S1_hat, (0, 0), 1.1)
        S2_sm = cv2.GaussianBlur(S2_hat, (0, 0), 1.1)
        dolp_hat = np.clip(np.hypot(S1_sm, S2_sm) / (S0_sm + 2e-3), 0.0, 1.0)

        # Normalize S0 back to unity linear exposure (S0_hat = 0.5 * 4 * 0.42 * S0 = 0.84 * S0)
        luma_u8 = np.clip(np.power(np.clip(S0_hat / 0.84, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
        s0_rgb = np.repeat(luma_u8[:, :, None], 3, axis=2)

        s0_und = cv2.remap(s0_rgb, mux, muy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        dolp_und = cv2.remap(dolp_hat, mux, muy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return s0_und, dolp_und

    def process_boson640_lwir(
        self,
        raw_lwir: np.ndarray,
        fx: float,
        rng: np.random.Generator,
        delta_t_kelvin: float = 5.0,
        netd_kelvin: float = 0.050,
    ) -> np.ndarray:
        """Route C1 physical sensor pipeline: 640x512 12um VOx uncooled LWIR (8-14 um),
        F/1.0 Ge lens + lambda=10um Airy diffraction PSF + 50 mK NETD + 25 mK column/row FPN."""
        H, W = raw_lwir.shape[:2]
        luma = raw_lwir[..., 0].astype(np.float32) if raw_lwir.ndim == 3 else raw_lwir.astype(np.float32)

        # 1. Long-wave infrared diffraction Airy PSF (1.22 * 10um * F/1.0 = 12.2um -> sigma ~ 0.52 px on 12um pitch!)
        luma_diff = cv2.GaussianBlur(luma, (0, 0), 0.52)

        (mfx, mfy, _, _, _, _, edge_w, mux, muy) = self._get_distortion_maps(W, H, fx, is_lwir=True)
        luma_d = cv2.remap(luma_diff, mfx, mfy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if self.aberration_scale > 0:
            bl = cv2.GaussianBlur(luma_d, (0, 0), 0.45 * self.aberration_scale)
            luma_d = luma_d * (1.0 - edge_w) + bl * edge_w

        # 2. Convert normalized thermal contrast [0..1] to physical temperature difference delta_t_kelvin
        #    and inject 50 mK temporal NETD + 25 mK microbolometer column/row spatial FPN!
        temp_k = luma_d * delta_t_kelvin
        noise_netd = rng.normal(0.0, netd_kelvin, (H, W)).astype(np.float32)
        fpn_col = rng.normal(0.0, 0.42 * netd_kelvin, (1, W)).astype(np.float32)
        fpn_row = rng.normal(0.0, 0.25 * netd_kelvin, (H, 1)).astype(np.float32)
        temp_meas = temp_k + noise_netd + fpn_col + fpn_row

        # Automatic gain control (AGC) to 8-bit thermal image with robust 1..99.5 percentile window
        lo = float(np.percentile(temp_meas, 1.0)) - 2.0 * netd_kelvin
        hi = max(float(np.percentile(temp_meas, 99.5)) + 2.0 * netd_kelvin, lo + 6.0 * netd_kelvin)
        u8 = np.clip((temp_meas - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
        rgb_lwir = np.repeat(u8[:, :, None], 3, axis=2)
        return cv2.remap(rgb_lwir, mux, muy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


# =============================================================================
# 4. 6-DoF Articulated Robot Manipulator Kinematics (Nominal Controller vs Physical Arm)
# =============================================================================

class SixDofRobotCell:
    """UR5e-class 6-DoF articulated robotic arm with realistic DH parameter mismatch,
    joint encoder repeatability jitter, Eye-in-Hand calibration error, and tool runout."""

    def __init__(self, rng: np.random.Generator):
        # Standard UR5e DH table: [a_m, d_m, alpha_rad, theta_offset_rad]
        self.dh_nom = np.array([
            [0.0000,  0.1625,  0.5 * np.pi, 0.0],
            [-0.4250, 0.0000,  0.0,         0.0],
            [-0.3922, 0.0000,  0.0,         0.0],
            [0.0000,  0.1333,  0.5 * np.pi, 0.0],
            [0.0000,  0.0997, -0.5 * np.pi, 0.0],
            [0.0000,  0.0996,  0.0,         0.0],
        ], dtype=np.float64)

        # True physical robot has unmodeled manufacturing/thermal DH tolerances (~1.5 mm absolute TCP drift!)
        self.dh_true = self.dh_nom.copy()
        self.dh_true[:, 0] += np.array([0.18, -0.32, 0.27, -0.14, 0.11, -0.08]) * 1e-3
        self.dh_true[:, 1] += np.array([0.24, -0.15, 0.19, -0.26, 0.21,  0.17]) * 1e-3
        self.dh_true[:, 2] += np.radians([0.035, -0.042, 0.038, -0.045, 0.032, -0.028])
        self.dh_true[:, 3] += np.radians([0.055, -0.062, 0.058, -0.050, 0.065, -0.045])

        self.joint_rep_rad = np.radians(0.0018)  # ~ +-0.024 mm ISO 9283 TCP repeatability!

        # Nominal vs True Eye-in-Hand flange -> Left-camera extrinsic:
        self.T_F2CL_nom = np.eye(4, dtype=np.float64)
        self.T_F2CL_nom[:3, 3] = np.array([-0.050, -0.045, 0.035])

        dR_he, _ = cv2.Rodrigues(np.radians(np.array([0.22, -0.26, 0.15])))  # ~0.37 deg hand-eye rot error!
        self.T_F2CL_true = np.eye(4, dtype=np.float64)
        self.T_F2CL_true[:3, :3] = dR_he @ self.T_F2CL_nom[:3, :3]
        self.T_F2CL_true[:3, 3] = self.T_F2CL_nom[:3, 3] + np.array([0.75, -0.58, 0.82]) * 1e-3  # 1.25 mm!

        # Right-camera physical thermal vergence drift (0.10 deg yaw + 0.03 deg pitch over 100 mm baseline)
        self.baseline_m = 0.100
        self.R_R_drift, _ = cv2.Rodrigues(np.radians(np.array([0.03, 0.10, -0.02])))

        # Wrist-mounted gripper / pipette assembly:
        # Micro-fiducial marker sits on the upper tool collar (never touches liquid, always in stereo FOV
        # at p_fid_in_camL_nom = [50, -24, 215] mm), while physical TCP (pipette tip / jaw center) sits
        # rigid_collar_to_tcp_F = [0, 0, -52] mm in world-down tool direction (+-0.89 mm assembly mount offset).
        p_fid_in_camL_nom = np.array([0.050, -0.024, 0.215], dtype=np.float64)
        self.p_fid_F_nom = self.T_F2CL_nom[:3, :3] @ p_fid_in_camL_nom + self.T_F2CL_nom[:3, 3]
        self.tool_mount_offset_F_m = np.array([0.65, -0.52, 0.44]) * 1e-3 + 0.18 * rng.normal(0.0, 0.0005, 3)
        self.p_fid_F_true = self.p_fid_F_nom + self.tool_mount_offset_F_m

        # Nominal & true collar -> TCP vector in flange frame (52 mm tool barrel below fiducial collar,
        # plus 0.12 mm micro-calibration residual between collar fiducial and tip apex!)
        self.v_fid2tcp_in_camL_nom = np.array([0.0, 0.046, 0.024], dtype=np.float64)  # ~52 mm downward along barrel
        self.p_tool_F_nom = self.p_fid_F_nom + self.T_F2CL_nom[:3, :3] @ self.v_fid2tcp_in_camL_nom
        tip_micro_err_F = rng.normal(0.0, 0.00008, 3)  # +-0.08 mm collar-to-tip local gauge tolerance
        self.p_tool_F_true = self.p_fid_F_true + self.T_F2CL_nom[:3, :3] @ self.v_fid2tcp_in_camL_nom + tip_micro_err_F

    @staticmethod
    def _dh_mat(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0,      sa,       ca,      d],
            [0.0,     0.0,      0.0,    1.0],
        ], dtype=np.float64)

    def fk(self, q: np.ndarray, use_true: bool = False) -> np.ndarray:
        dh = self.dh_true if use_true else self.dh_nom
        T = np.eye(4, dtype=np.float64)
        for i in range(6):
            T = T @ self._dh_mat(dh[i, 0], dh[i, 1], dh[i, 2], q[i] + dh[i, 3])
        return T

    def ik_nom(self, T_flange_goal: np.ndarray, q_seed: np.ndarray, max_iter: int = 60) -> np.ndarray:
        """Exact 6-DoF inverse kinematics using ONLY controller's nominal DH table.
        Uses smooth Frobenius SO(3) + position least-squares with multi-seed fallback (<5 ms, <1e-9 m)."""
        p_goal = T_flange_goal[:3, 3]
        R_goal = T_flange_goal[:3, :3]

        def resid(q: np.ndarray) -> np.ndarray:
            T_c = self.fk(q, use_true=False)
            return np.concatenate([
                T_c[:3, 3] - p_goal,
                0.25 * (T_c[:3, :3] - R_goal).ravel(),
            ])

        sol = least_squares(resid, q_seed.astype(np.float64), method="lm", max_nfev=350)
        T_chk = self.fk(sol.x, use_true=False)
        if float(np.linalg.norm(T_chk[:3, 3] - p_goal)) < 1e-6 and float(sol.cost) < 1e-10:
            return sol.x

        # Multi-start elbow-up/down search guaranteeing exact (< 0.001 mm) controller IK convergence
        best_q, best_c = sol.x, float(sol.cost)
        seeds = [q_seed + np.array([0.0, -0.25, 0.35, -0.15, 0.0, 0.0])]
        for k in range(12):
            ang = -np.pi + k * (2.0 * np.pi / 12.0)
            seeds.append(np.array([0.0, -1.35, 1.65, -0.35, 1.57 * (1 if k % 2 == 0 else -1), ang]))
        for qs in seeds:
            s2 = least_squares(resid, qs, method="lm", max_nfev=350)
            if float(s2.cost) < best_c:
                best_q, best_c = s2.x, float(s2.cost)
            if best_c < 1e-11:
                break
        return best_q

    def move_arm(self, T_flange_nom_cmd: np.ndarray, q_seed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Solve nominal IK and add physical joint encoder repeatability noise."""
        q_cmd = self.ik_nom(T_flange_nom_cmd, q_seed)
        return q_cmd + rng.normal(0.0, self.joint_rep_rad, 6)

    def true_camera_fid_tcp_world(self, q_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (T_world_from_camL_true [4x4, m], p_fid_world_true_m [3], p_tcp_world_true_m [3])."""
        T_WF_true = self.fk(q_phys, use_true=True)
        T_W_CL_true = T_WF_true @ self.T_F2CL_true
        p_fid_W_true = T_WF_true[:3, :3] @ self.p_fid_F_true + T_WF_true[:3, 3]
        p_tcp_W_true = T_WF_true[:3, :3] @ self.p_tool_F_true + T_WF_true[:3, 3]
        return T_W_CL_true, p_fid_W_true, p_tcp_W_true

    def true_camera_and_tool_world(self, q_phys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        T_W_CL_true, p_fid_W_true, _ = self.true_camera_fid_tcp_world(q_phys)
        return T_W_CL_true, p_fid_W_true

    def nom_flange_for_camL(self, T_W_CL_desired: np.ndarray) -> np.ndarray:
        return T_W_CL_desired @ np.linalg.inv(self.T_F2CL_nom)

    def nom_flange_for_tool_pos(self, p_tool_W_goal: np.ndarray, R_flange_nom: np.ndarray) -> np.ndarray:
        T_F = np.eye(4, dtype=np.float64)
        T_F[:3, :3] = R_flange_nom
        T_F[:3, 3] = p_tool_W_goal - R_flange_nom @ self.p_tool_F_nom
        return T_F


# =============================================================================
# 5. Resolution-Adaptive & Polarization-Gated Multi-Modal 8-DoF Glassware Solver
# =============================================================================

class MultiModalEdgeField:
    """Resolution-scaled & modality-aware directional rim edge detector:
      - RGB / LWIR: tangent-coherent directional gradient + clutter/mask gating
      - Polarization (IMX250MZR): Stokes-gated outward polarization drop (-d(DoLP)/d(nu) > 0)
        fused with DoLP-weighted intensity gradient, crushing diffuse background clutter
        while preserving sub-pixel grazing Fresnel rim localization!"""

    def __init__(self, obs: ViewObservation, sigma_px: float, mode: str = "rgb"):
        self.obs = obs
        self.sigma = max(float(sigma_px), 0.72)
        self.mode = mode

        g = obs.img_rgb.astype(np.float32)
        g_blur = cv2.GaussianBlur(g, (0, 0), self.sigma)
        self.gx = cv2.Sobel(g_blur, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        self.gy = cv2.Sobel(g_blur, cv2.CV_32F, 0, 1, ksize=3) / 8.0

        self.dolp_blur: np.ndarray | None = None
        self.dgx: np.ndarray | None = None
        self.dgy: np.ndarray | None = None
        if obs.dolp is not None and mode == "polarized":
            d_scaled = obs.dolp.astype(np.float32) * 255.0
            self.dolp_blur = cv2.GaussianBlur(obs.dolp.astype(np.float32), (0, 0), max(self.sigma, 1.0))
            d_b = cv2.GaussianBlur(d_scaled, (0, 0), self.sigma)
            self.dgx = cv2.Sobel(d_b, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            self.dgy = cv2.Sobel(d_b, cv2.CV_32F, 0, 1, ksize=3) / 8.0

        self.grad_mag = np.sqrt((self.gx ** 2 + self.gy ** 2).sum(axis=2)) + 1e-6
        if self.dgx is not None:
            self.dgrad_mag = np.hypot(self.dgx, self.dgy) + 1e-6

    def find_rim_edges(
        self,
        uv: np.ndarray,
        nu: np.ndarray,
        half_px: float,
        clutter_safe: bool = True,
        mask_gate_px: float = 22.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        step = max(0.50, self.sigma / 2.4)
        t = np.arange(-half_px, half_px + 1e-6, step)
        K = len(t)
        N = len(uv)
        pts_full = uv[:, None, :] + t[None, :, None] * nu[:, None, :]
        pts_loc = self.obs.to_local(pts_full.reshape(-1, 2))

        gx_s = bilinear_sample(self.gx, pts_loc)
        gy_s = bilinear_sample(self.gy, pts_loc)
        nn = np.repeat(nu[:, None, :], K, axis=1).reshape(-1, 2)

        dir_deriv = gx_s * nn[:, 0:1] + gy_s * nn[:, 1:2]
        rgb_dir = np.linalg.norm(dir_deriv, axis=1).reshape(N, K)
        rgb_tot = bilinear_sample(self.grad_mag, pts_loc).reshape(N, K)
        rgb_align = np.clip(rgb_dir / (rgb_tot + 1e-5), 0.0, 1.0)

        if self.mode == "polarized" and self.dgx is not None and self.dolp_blur is not None:
            # Across outer glass rim (+nu outward), DoLP drops sharply from high Fresnel glass (~0.4) to ~0!
            dgx_s = bilinear_sample(self.dgx, pts_loc)
            dgy_s = bilinear_sample(self.dgy, pts_loc)
            d_outward = dgx_s * nn[:, 0] + dgy_s * nn[:, 1]
            pol_drop = np.maximum(0.0, -d_outward).reshape(N, K)
            pol_tot = bilinear_sample(self.dgrad_mag, pts_loc).reshape(N, K)
            pol_align = np.clip(pol_drop / (pol_tot + 1e-5), 0.0, 1.0)

            # Sample local DoLP 1.5*sigma INSIDE the candidate boundary (t - 1.5*sigma):
            # True dielectric glass wall has high interior DoLP (>0.12), whereas unpolarized diffuse
            # background stripes have near-zero DoLP (<0.03), gating out diffuse background clutter!
            pts_in = uv[:, None, :] + (t[None, :, None] - 1.5 * self.sigma) * nu[:, None, :]
            dolp_in = bilinear_sample(self.dolp_blur, self.obs.to_local(pts_in.reshape(-1, 2))).reshape(N, K)
            glass_pol_gate = np.clip((dolp_in - 0.035) / 0.14, 0.08, 1.0)

            dir_strength = rgb_dir * glass_pol_gate + 2.4 * pol_drop
            align_ratio = np.maximum(rgb_align * glass_pol_gate, pol_align)
        else:
            dir_strength = rgb_dir
            align_ratio = rgb_align

        if clutter_safe:
            coherent_score = np.where(align_ratio >= 0.87, dir_strength, dir_strength * (align_ratio ** 4))
            if self.obs.mask_dist is not None:
                md = bilinear_sample(self.obs.mask_dist, pts_loc).reshape(N, K)
                gate = np.where(md <= mask_gate_px, 1.0, np.exp(-0.5 * ((md - mask_gate_px) / (0.45 * mask_gate_px + 1.0)) ** 2))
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
            cand = np.nonzero(b >= 0.22 * b.max())[0]
            pick = cand[np.argmax(pos[cand])]
            off[i] = pos[pick]
            conf[i] = float(align_ratio[i, j[pick]])

        return off, conf


class ResolutionAdaptivePyramid:
    """Resolution-covariant 8-orientation gradient pyramid supporting 5MP (2448x2048) down to LWIR (640x512)."""
    N_ORI = 8

    def __init__(self, obs: ViewObservation, px_scale: float, mode: str = "rgb"):
        self.obs = obs
        self.down = max(1, int(round(4.0 * px_scale)))
        g = obs.img_rgb.astype(np.float32)
        if self.down > 1:
            g = cv2.resize(g, None, fx=1.0 / self.down, fy=1.0 / self.down, interpolation=cv2.INTER_AREA)
        g = cv2.GaussianBlur(g, (0, 0), 0.9)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2))
        if obs.dolp is not None and mode == "polarized":
            d = cv2.resize(obs.dolp.astype(np.float32) * 255.0, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA)
            dgx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
            dgy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
            mag = mag * np.clip(d / 35.0, 0.15, 1.0) + 2.2 * np.hypot(dgx, dgy)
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
        for sg_ref in (36.0, 11.0):
            sg_eff = max(1.0, (sg_ref * px_scale) / self.down)
            m = np.stack([cv2.GaussianBlur(bins[..., k], (0, 0), sg_eff) for k in range(self.N_ORI)], -1)
            self.maps.append(m / (m.max() + 1e-9))

    def sample(self, uv_full: np.ndarray, normal_ang: np.ndarray, level: int) -> np.ndarray:
        xy = (self.obs.to_local(uv_full) + 0.5) / self.down - 0.5
        v = bilinear_sample(self.maps[level], xy)
        pos = (normal_ang % np.pi) / np.pi * self.N_ORI
        lo = np.floor(pos).astype(int) % self.N_ORI
        fr = pos - np.floor(pos)
        idx = np.arange(len(uv_full))
        return v[idx, lo] * (1.0 - fr) + v[idx, (lo + 1) % self.N_ORI] * fr


class AdaptiveMultiModalSolver(DahuaGlass6DSolver):
    """Resolution-covariant, multi-modal extension of DahuaGlass6DSolver for fair head-to-head
    comparison across 5MP RGB (Route A), 5MP IMX250MZR Polarization (Route B), and 640x512 LWIR (Route C)."""

    def __init__(self, vessel: GlassMeshModel, sensor_mode: str = "rgb", use_spout_3d: bool = True):
        super().__init__(vessel, clutter_safe=True, use_spout_3d=use_spout_3d)
        self.sensor_mode = sensor_mode

    def solve_adaptive(
        self,
        views_raw: list[ViewObservation],
        init_rim_rig: np.ndarray,
        init_up_rig: np.ndarray,
        search_box: tuple[float, float] = (0.015, 6.0),
        bench_plane: tuple[np.ndarray, float] | None = None,
        solve_height_from_bench: bool = True,
        fast_local_refine: bool = False,
    ) -> tuple[Pose8D, dict]:
        t0 = time.time()
        fx_ref = float(views_raw[0].cam.fx)
        px_scale = fx_ref / 1160.0  # 2.0 at 5MP (fx=2320), 0.654 at 640x512 LWIR (fx=758.3)

        up0 = np.asarray(init_up_rig, dtype=np.float64)
        up0 /= np.linalg.norm(up0) + 1e-15
        rim0 = np.asarray(init_rim_rig, dtype=np.float64)

        bench_locked = (bench_plane is not None and solve_height_from_bench)
        if bench_locked:
            up0 = np.asarray(bench_plane[0], dtype=np.float64)
            up0 /= np.linalg.norm(up0) + 1e-15
            search_box = (search_box[0], 0.35)

        margin_px = int(max(36, round(68.0 * px_scale)))
        views = [v.cropped(self.vessel, rim0, up0, margin=margin_px) for v in views_raw]

        init_pose = Pose8D(base=rim0 - up0 * self.vessel.origin_h, axis=up0.copy(), yaw=0.0, sr=1.0, sh=1.0)

        # Resolution-scaled smoothing sigmas (clamped >= 0.75 px on LWIR so sub-pixel peak parabola stays exact)
        sg_c = max(1.6, 3.0 * px_scale)
        sg_m = max(1.1, 1.5 * px_scale)
        sg_f = max(0.78, 1.0 * px_scale)
        mask_gate = 22.0 * px_scale

        fields_c = [MultiModalEdgeField(v, sg_c, self.sensor_mode) for v in views]
        fields_m = [MultiModalEdgeField(v, sg_m, self.sensor_mode) for v in views]
        fields_f = [MultiModalEdgeField(v, sg_f, self.sensor_mode) for v in views]

        if fast_local_refine:
            # Close-up servo step q1 already starts within +-3 mm of rim; use small 7-point local seed jitter
            rng = np.random.default_rng(0)
            jit = np.vstack([np.zeros(3), rng.normal(0.0, 0.0015, (6, 3))])
            cands = [Pose8D(init_pose.base + dj, init_pose.axis.copy(), 0.0, 1.0, 1.0) for dj in jit]
        else:
            # Global 2-level coarse pose search using resolution-scaled pyramids
            rng = np.random.default_rng(0)
            pyramids = [ResolutionAdaptivePyramid(v, px_scale, self.sensor_mode) for v in views]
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

            n1 = int(np.clip(800 * ((search_box[0] / 0.012) ** 2), 800, 2600))
            bases1 = init_pose.base + rng.uniform(-search_box[0], search_box[0], (n1, 3))
            tl1 = np.radians(search_box[1]) * rng.uniform(-1.0, 1.0, (n1, 2))
            bases1[0], tl1[0] = init_pose.base, 0.0
            axes1 = init_pose.axis[None, :] + tl1[:, 0:1] * F0[:, 0] + tl1[:, 1:2] * F0[:, 1]
            axes1 /= np.linalg.norm(axes1, axis=1, keepdims=True)
            s1 = score_batch(bases1, axes1, level=0)

            top = np.argsort(-s1)[:120]
            children = 10
            b2 = np.repeat(bases1[top], children, axis=0)
            t2 = np.repeat(tl1[top], children, axis=0)
            kid = (np.arange(len(b2)) % children) != 0
            b2[kid] += rng.normal(0.0, 0.0026, (int(kid.sum()), 3))
            if search_box[1] > 0.5:
                t2[kid] += rng.normal(0.0, np.radians(1.2), (int(kid.sum()), 2))
            else:
                t2[:] = 0.0
            a2 = init_pose.axis[None, :] + t2[:, 0:1] * F0[:, 0] + t2[:, 1:2] * F0[:, 1]
            a2 /= np.linalg.norm(a2, axis=1, keepdims=True)
            s2 = score_batch(b2, a2, level=1)
            cands = [Pose8D(b2[i], a2[i], 0.0, 1.0, 1.0) for i in np.argsort(-s2)]

        z_approx = max(0.12, float(np.linalg.norm(rim0 - views[0].cam.C_rig)))
        r_lip_px = float(fx_ref * self.vessel.R_lip / z_approx)
        max_safe_half = float(np.clip(0.50 * r_lip_px, 8.0 * px_scale, 30.0 * px_scale))
        free_core = [0, 1, 2, 6] if bench_locked else [0, 1, 2, 3, 4, 6]
        tilt_prior_deg = 0.8 if bench_locked else 10.0

        def gn_stage(stage_fields, start_pose, sigma, half_px, spacing_px, iters, use_3d, trim_sp):
            # Temporarily inject mask_gate into find_rim_edges via closure wrapper
            cur = start_pose.copy()
            eps_full = np.array([1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 2e-3, 1e-4, 1e-4])
            eps = eps_full[free_core if not use_3d else ([0, 1, 2, 5, 6] if bench_locked else [0, 1, 2, 3, 4, 5, 6])]
            f_idx = free_core if not use_3d else ([0, 1, 2, 5, 6] if bench_locked else [0, 1, 2, 3, 4, 5, 6])
            F_prior = frame_from_axis_yaw(init_pose.axis, 0.0)
            cov, rms = 0.0, np.inf
            p_stride = max(1, int(round(spacing_px / (3.0 * px_scale))))

            for _ in range(iters):
                P0_l, e_l, nu_l, vi_l, az_l = [], [], [], [], []
                tot = 0
                for vi, v in enumerate(views):
                    if use_3d:
                        uv, nu, P0, az = self.mesh3d_contour(v.cam, cur, zone=(0.90, 1.01), spacing_px=spacing_px)
                    else:
                        uv, nu, P0, az = self.axisymmetric_contour(v.cam, cur, zone=(0.90, 1.01), spacing_px=spacing_px, profile_stride=p_stride)
                    if len(uv) == 0:
                        continue
                    if v.occluder_mask is not None:
                        vis_ray = bilinear_sample(v.occluder_mask.astype(np.float32), v.to_local(uv)) <= 0.1
                        uv, nu, P0, az = uv[vis_ray], nu[vis_ray], P0[vis_ray], az[vis_ray]
                        if len(uv) == 0:
                            continue
                    tot += len(uv)
                    off, _ = stage_fields[vi].find_rim_edges(uv, nu, half_px, clutter_safe=True, mask_gate_px=mask_gate)
                    ok = ~np.isnan(off)
                    if not ok.any():
                        continue
                    P0_l.append(P0[ok])
                    e_l.append(uv[ok] + off[ok, None] * nu[ok])
                    nu_l.append(nu[ok])
                    vi_l.append(np.full(int(ok.sum()), vi, dtype=np.int64))
                    az_l.append(az[ok])
                if not P0_l:
                    return cur, 0.0, np.inf
                P0_all, e_all, nu_all = np.vstack(P0_l), np.vstack(e_l), np.vstack(nu_l)
                vi_all, az_all = np.concatenate(vi_l), np.concatenate(az_l)
                if len(P0_all) < 10:
                    return cur, 0.0, np.inf

                def eval_r(s: Pose8D) -> np.ndarray:
                    R = s.rotation_matrix() if use_3d else frame_from_axis_yaw(s.axis, 0.0)
                    X = (P0_all * np.array([s.sr, s.sr, s.sh])) @ R.T + s.base
                    r = np.empty(len(P0_all), dtype=np.float64)
                    for vi, v in enumerate(views):
                        sel = vi_all == vi
                        if sel.any():
                            r[sel] = np.sum((v.cam.project(X[sel]) - e_all[sel]) * nu_all[sel], axis=1)
                    return r

                def eval_p(s: Pose8D) -> np.ndarray:
                    return np.array([
                        (s.base[0] - init_pose.base[0]) / 0.03,
                        (s.base[1] - init_pose.base[1]) / 0.03,
                        (s.base[2] - init_pose.base[2]) / 0.03,
                        float(F_prior[:, 0] @ s.axis) / np.radians(tilt_prior_deg),
                        float(F_prior[:, 1] @ s.axis) / np.radians(tilt_prior_deg),
                        np.log(s.sr / init_pose.sr) / 0.16,
                        np.log(s.sh / init_pose.sh) / 0.16,
                    ], dtype=np.float64)

                for _ in range(3):
                    r0 = eval_r(cur)
                    p0 = eval_p(cur)
                    mad = 1.4826 * float(np.median(np.abs(r0 - np.median(r0))))
                    scale = max(mad, 0.30 * sigma, 0.25 * px_scale)
                    w = tukey_weights(r0, 4.685 * scale)
                    if trim_sp and len(r0) >= 24:
                        sec = np.floor((az_all % (2.0 * np.pi)) / (2.0 * np.pi / 18.0)).astype(int) % 18
                        sec_out = [(float(np.median(-r0[sec == s_id])), s_id) for s_id in range(18) if (sec == s_id).sum() >= 2]
                        if sec_out:
                            best_b, sp_s = max(sec_out)
                            if best_b > max(1.8 * scale, 1.2 * px_scale):
                                for nb in ((sp_s - 1) % 18, sp_s, (sp_s + 1) % 18):
                                    w[(sec == nb) & ((-r0) > 0.9 * px_scale)] *= 0.02
                    w = w / (scale ** 2)
                    J = np.empty((len(r0), len(f_idx)), dtype=np.float64)
                    Jp = np.empty((len(p0), len(f_idx)), dtype=np.float64)
                    for k in range(len(f_idx)):
                        ds = np.zeros(len(f_idx)); ds[k] = eps[k]
                        s2_p = cur.moved(ds, f_idx)
                        J[:, k] = (eval_r(s2_p) - r0) / eps[k]
                        Jp[:, k] = (eval_p(s2_p) - p0) / eps[k]
                    A = J.T @ (J * w[:, None]) + Jp.T @ Jp
                    g_v = J.T @ (w * r0) + Jp.T @ p0
                    reg = 1e-3 * np.diag(np.diag(A)) + 1e-12 * np.eye(len(f_idx))
                    cur = cur.moved(np.linalg.solve(A + reg, -g_v), f_idx)

                rf = eval_r(cur)
                good = np.abs(rf) < 2.1 * max(sigma, 0.85 * px_scale)
                cov = float(good.sum() / max(tot, 1))
                rms = float(np.sqrt(np.mean(rf[good] ** 2))) if good.any() else np.inf
            return cur, cov, rms

        best_core: tuple[Pose8D, float, float] | None = None
        used: list[Pose8D] = []
        ci = 0
        stage_schedule = ((3, 1),) if fast_local_refine else ((6, 2), (10, 3))
        for n_starts, n_keep in stage_schedule:
            runs = []
            while len(runs) < n_starts and ci < len(cands):
                c = cands[ci]; ci += 1
                if any(np.linalg.norm(c.base - u.base) < 3e-3 for u in used):
                    continue
                used.append(c)
                p_p, cv_p, rm_p = gn_stage(
                    fields_c, c, sg_c, min(30.0 * px_scale, max_safe_half),
                    max(2.0, 6.0 * px_scale), 5, False, False,
                )
                runs.append((p_p, cv_p, rm_p))
            runs.sort(key=lambda x: (round(x[1], 1), -x[2]), reverse=True)
            for p_pre, _, _ in runs[:n_keep]:
                p_c, cv_f, rm_f = gn_stage(
                    fields_m, p_pre, sg_m, min(22.0 * px_scale, max_safe_half),
                    max(1.5, 3.0 * px_scale), 5, False, self.vessel.has_spout,
                )
                p_c, cv_f, rm_f = gn_stage(
                    fields_f, p_c, sg_f, min(12.0 * px_scale, max_safe_half),
                    max(1.2, 2.0 * px_scale), 4, False, self.vessel.has_spout,
                )
                tilt = np.degrees(np.arccos(np.clip(float(p_c.axis @ init_pose.axis), -1.0, 1.0)))
                if np.any(np.abs(p_c.base - init_pose.base) > 1.6 * search_box[0] + 0.008) or tilt > 2.6 * search_box[1] + 1.5:
                    cv_f = 0.0
                if best_core is None or (round(cv_f, 1), -rm_f) > (round(best_core[1], 1), -best_core[2]):
                    best_core = (p_c, cv_f, rm_f)
            if best_core is not None and best_core[1] >= 0.50 and best_core[2] <= 1.7 * px_scale:
                break

        pose, cov, rms = best_core

        # Differential 3D spout yaw recovery & guarded 3D mesh polish (scaled by px_scale)
        spout_snr = 0.0
        if self.use_spout_3d and cov >= 0.42:
            yaw_grid = np.linspace(-np.pi, np.pi, 180, endpoint=False)
            resps = []
            for vi, v in enumerate(views):
                uv, nu, _, az_v = self.axisymmetric_contour(v.cam, pose, zone=(0.92, 1.01), spacing_px=max(1.5, 2.0 * px_scale))
                if len(uv) == 0:
                    continue
                off_v, _ = fields_m[vi].find_rim_edges(uv, nu, 26.0 * px_scale, clutter_safe=True, mask_gate_px=mask_gate * 1.2)
                ok = ~np.isnan(off_v)
                if not ok.any():
                    continue
                pos_p = np.clip((off_v[ok] - np.median(off_v[ok])) / px_scale, -1.0, 25.0)
                rv = np.zeros(len(yaw_grid))
                for k, y_c in enumerate(yaw_grid):
                    dth = np.angle(np.exp(1j * (az_v[ok] - (self.vessel.spout_az_rad + y_c))))
                    kern = np.exp(-0.5 * (dth / np.radians(12.0)) ** 2)
                    den = kern.sum()
                    rv[k] = float((pos_p * kern).sum() / den) if den > 1.5 else 0.0
                resps.append(rv)
            if resps:
                r_min = np.min(np.stack(resps, 0), 0) if len(resps) >= 2 else resps[0]
                bk = int(np.argmax(r_min))
                pose.yaw = float(yaw_grid[bk])
                opp = np.abs(np.angle(np.exp(1j * (yaw_grid - pose.yaw)))) > np.radians(45.0)
                spout_snr = float((r_min[bk] - np.median(r_min[opp])) / (np.std(r_min[opp]) + 0.35))
                if spout_snr >= 5.5 and r_min[bk] >= 2.8:
                    p_3d, cv_3, rm_3 = gn_stage(fields_f, pose, sg_f, 10.0 * px_scale, max(1.3, 2.0 * px_scale), 3, True, False)
                    if cv_3 >= 0.50 and rm_3 <= 1.35 * px_scale and np.linalg.norm(p_3d.rim_center(self.vessel) - pose.rim_center(self.vessel)) <= 1.3e-3:
                        pose, cov, rms = p_3d, cv_3, rm_3

        # True physical height sh from calibrated bench plane contact
        if bench_plane is not None and solve_height_from_bench:
            n_b, d_b = bench_plane
            n_b = np.asarray(n_b, dtype=np.float64) / np.linalg.norm(n_b)
            rim_pt = pose.rim_center(self.vessel)
            den = float(n_b @ pose.axis)
            if abs(den) > 0.2:
                sh_est = float((n_b @ rim_pt + d_b) / den) / self.vessel.origin_h
                if 0.80 <= sh_est <= 1.25:
                    pose.sh = sh_est
                    pose.base = rim_pt - pose.axis * (self.vessel.origin_h * pose.sh)

        rim_final = pose.rim_center(self.vessel)
        d_cam = np.mean([v.cam.C_rig for v in views], axis=0) - rim_final
        lip_deg = float(np.degrees(np.arcsin(np.clip(abs(d_cam @ pose.axis) / (np.linalg.norm(d_cam) + 1e-12), 0.0, 1.0))))
        cam_c = np.array([v.cam.C_rig for v in views])
        has_orth = (len(views) >= 3) or (float(np.ptp(cam_c @ up0)) >= 0.025)
        trusted = bool(cov >= 0.45 and (rms / px_scale) <= 1.75 and lip_deg >= (2.0 if has_orth else 10.0))

        return pose, dict(
            trusted=trusted,
            coverage=round(cov, 4),
            rms_norm_px=round(rms / px_scale, 4),
            lip_view_deg=round(lip_deg, 2),
            spout_snr=round(spout_snr, 2),
            sr=round(pose.sr, 5),
            sh=round(pose.sh, 5),
            seconds=round(time.time() - t0, 3),
        )


# =============================================================================
# 6. Multi-Modal Tool Fiducial & Chromatic Confocal Optical Probe Simulators
# =============================================================================

def detect_tool_fiducial_multimodal(
    img_L: np.ndarray,
    img_R: np.ndarray,
    cam_L: PinholeCam,
    cam_R: PinholeCam,
    sensor_mode: str = "rgb",
    dolp_L: np.ndarray | None = None,
    dolp_R: np.ndarray | None = None,
    expected_rig_m: np.ndarray | None = None,
) -> np.ndarray | None:
    """Detect & triangulate the 2.4 mm tool-tip fiducial across RGB, Monochrome Polarization
    (crossed-polarizer retro-marker with DoLP > 0.65 & bright core), or LWIR Thermal (warm emitter)."""
    uvs = []
    for vi, (img, cam) in enumerate(((img_L, cam_L), (img_R, cam_R))):
        H, W = img.shape[:2]
        # Gate search within +-16 mm of nominal expected wrist-mounted tool position in FOV!
        roi_mask = np.ones((H, W), dtype=bool)
        if expected_rig_m is not None:
            uv0 = cam.project(expected_rig_m[None, :])[0]
            rad_px = max(18, int(round(0.016 * cam.fx / max(0.12, float(np.linalg.norm(expected_rig_m - cam.C_rig))))))
            yy_g, xx_g = np.ogrid[:H, :W]
            roi_mask = ((xx_g - uv0[0]) ** 2 + (yy_g - uv0[1]) ** 2) <= (rad_px ** 2)

        if sensor_mode == "rgb":
            r = img[:, :, 0].astype(np.float32)
            g = img[:, :, 1].astype(np.float32)
            b = img[:, :, 2].astype(np.float32)
            score = np.maximum(0.0, r - 1.25 * np.maximum(g, b))
            thresh = 25.0
        else:
            # Bright LED / warm SMD pin micro-fiducial inside the known wrist-tool window
            luma = img[:, :, 0].astype(np.float32)
            bg_p90 = float(np.percentile(luma[roi_mask], 90.0)) if roi_mask.any() else 160.0
            score = np.maximum(0.0, luma - bg_p90)
            pk_val = float(score[roi_mask].max()) if roi_mask.any() else 0.0
            thresh = max(10.0, 0.42 * pk_val)

        score = np.where(roi_mask, score, 0.0)
        m = score > thresh
        if m.sum() < 3:
            return None
        pk_y, pk_x = np.unravel_index(int(np.argmax(score)), score.shape)
        blob_r = max(10, int(round(0.008 * cam.fx / 0.21)))
        yy, xx = np.nonzero(m & ((np.arange(H)[:, None] - pk_y) ** 2 + (np.arange(W)[None, :] - pk_x) ** 2 <= (blob_r ** 2)))
        if len(xx) < 3:
            return None
        w = score[yy, xx]
        cx = float((xx * w).sum() / w.sum()) + 0.5
        cy = float((yy * w).sum() / w.sum()) + 0.5
        uvs.append((cx, cy))

    (uL, vL), (uR, vR) = uvs
    rL = (np.array([(uL - cam_L.cx) / cam_L.fx, (vL - cam_L.cy) / cam_L.fy, 1.0])) @ cam_L.R_rig_to_cam
    dR = (np.array([(uR - cam_R.cx) / cam_R.fx, (vR - cam_R.cy) / cam_R.fy, 1.0])) @ cam_R.R_rig_to_cam
    B = cam_R.C_rig - cam_L.C_rig
    A = np.column_stack([rL, -dR])
    lam, _, _, _ = np.linalg.lstsq(A, B, rcond=None)
    P_tri = 0.5 * ((cam_L.C_rig + lam[0] * rL) + (cam_R.C_rig + lam[1] * dR))
    if expected_rig_m is not None and float(np.linalg.norm(P_tri - expected_rig_m)) > 0.010:
        return None
    return P_tri


def simulate_chromatic_confocal_scan(
    deformed_world_mesh_mm: trimesh.Trimesh,
    est_target_world_mm: np.ndarray,
    up_world: np.ndarray,
    est_R_lip_mm: float,
    target_kind: str,  # "rim" or "grasp"
    rng: np.random.Generator,
    max_na_deg: float = 24.0,
) -> dict:
    """Simulate a non-contact coaxial chromatic confocal optical probe (Micro-Epsilon IFS2405-10 class:
    +-24 deg max specular tilt angle on smooth glass, +-3 um axial noise, +-0.025 mm robot encoder jitter).
    Sweeps 4 cardinal radial profiles across the visually predicted lip torus (or horizontal wall scan
    for body grasp) to lock true physical surface coordinates."""
    F_up = frame_from_axis_yaw(up_world, 0.0)
    e1, e2 = F_up[:, 0], F_up[:, 1]
    cos_na = float(np.cos(np.radians(max_na_deg)))

    if target_kind == "rim":
        # Probe looks straight DOWN (-up_world) from 45 mm above rim plane across 8 radial arms (every 45 deg)
        # so at most 1 arm hits a pouring spout, leaving 5-7 clean non-spout lip crest points for circle fitting!
        beam_dir = -up_world
        arm_angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
        arm_hits = []
        arm_radii = []
        total_rays = 0
        valid_na_hits = 0
        for ang in arm_angles:
            d_rad = np.cos(ang) * e1 + np.sin(ang) * e2
            r_samples = est_R_lip_mm + np.linspace(-3.8, 3.8, 19)
            jitter = rng.normal(0.0, 0.024, (19, 3))  # robot wrist scan encoder jitter
            origins = (
                est_target_world_mm[None, :]
                + up_world[None, :] * 45.0
                + r_samples[:, None] * d_rad[None, :]
                + jitter
            )
            dirs = np.repeat(beam_dir[None, :], 19, axis=0)
            total_rays += 19
            ok, pts, nrms = raycast_smooth_mesh_mm(deformed_world_mesh_mm, origins, dirs)
            na_ok = ok & (np.abs(nrms @ (-beam_dir)) >= cos_na)
            valid_na_hits += int(na_ok.sum())
            if na_ok.sum() >= 2:
                pts_meas = pts[na_ok] + beam_dir[None, :] * rng.normal(0.0, 0.003, (int(na_ok.sum()), 1))
                z_heights = (pts_meas - est_target_world_mm[None, :]) @ up_world
                crest_pt = pts_meas[int(np.argmax(z_heights))]
                rel = crest_pt - est_target_world_mm
                arm_hits.append(crest_pt)
                arm_radii.append(float(np.hypot(rel @ e1, rel @ e2)))

        if len(arm_hits) >= 4:
            arr_h = np.array(arm_hits)
            r_arr = np.array(arm_radii)
            # Trim any protruding spout outlier (> 1.8 mm from median radial distance)
            inl = np.abs(r_arr - np.median(r_arr)) <= 1.8
            if inl.sum() >= 4:
                arr_h = arr_h[inl]
            x_loc = (arr_h - est_target_world_mm[None, :]) @ e1
            y_loc = (arr_h - est_target_world_mm[None, :]) @ e2
            z_loc = (arr_h - est_target_world_mm[None, :]) @ up_world
            # Algebraic 2D circle fit (x - cx)^2 + (y - cy)^2 = R^2 — works for ANY subset of >= 4 azimuths!
            A_c = np.column_stack([2.0 * x_loc, 2.0 * y_loc, np.ones(len(x_loc))])
            b_c = x_loc ** 2 + y_loc ** 2
            if np.linalg.cond(A_c) < 1e4:
                cx_l, cy_l, _ = np.linalg.lstsq(A_c, b_c, rcond=None)[0]
                cz_l = float(np.median(z_loc))
                refined = est_target_world_mm + cx_l * e1 + cy_l * e2 + cz_l * up_world
                if np.linalg.norm(refined - est_target_world_mm) <= 5.0:
                    return dict(ok=True, refined_target_mm=refined, valid_hits=valid_na_hits, total_rays=total_rays)
        return dict(ok=False, refined_target_mm=est_target_world_mm, valid_hits=valid_na_hits, total_rays=total_rays)

    # For body grasp target: 6-azimuth horizontal confocal scan at 35% height + algebraic circle fit!
    arm_hits = []
    total_rays = 0
    valid_na_hits = 0
    for ang in np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False):
        d_rad = np.cos(ang) * e1 + np.sin(ang) * e2
        beam_dir = -d_rad
        lat_offsets = np.linspace(-3.0, 3.0, 11)
        d_tan = np.cross(up_world, d_rad)
        origins = (
            est_target_world_mm[None, :]
            + d_rad[None, :] * (est_R_lip_mm + 48.0)
            + lat_offsets[:, None] * d_tan[None, :]
            + rng.normal(0.0, 0.024, (11, 3))
        )
        dirs = np.repeat(beam_dir[None, :], 11, axis=0)
        total_rays += 11
        ok, pts, nrms = raycast_smooth_mesh_mm(deformed_world_mesh_mm, origins, dirs)
        na_ok = ok & (np.abs(nrms @ (-beam_dir)) >= cos_na)
        valid_na_hits += int(na_ok.sum())
        if na_ok.sum() >= 2:
            pts_meas = pts[na_ok] + beam_dir[None, :] * rng.normal(0.0, 0.003, (int(na_ok.sum()), 1))
            apex = pts_meas[int(np.argmax((pts_meas - est_target_world_mm[None, :]) @ d_rad))]
            arm_hits.append(apex)

    if len(arm_hits) >= 4:
        arr_h = np.array(arm_hits)
        x_loc = (arr_h - est_target_world_mm[None, :]) @ e1
        y_loc = (arr_h - est_target_world_mm[None, :]) @ e2
        A_c = np.column_stack([2.0 * x_loc, 2.0 * y_loc, np.ones(len(x_loc))])
        b_c = x_loc ** 2 + y_loc ** 2
        if np.linalg.cond(A_c) < 1e4:
            cx_l, cy_l, _ = np.linalg.lstsq(A_c, b_c, rcond=None)[0]
            refined = est_target_world_mm + cx_l * e1 + cy_l * e2
            if np.linalg.norm(refined - est_target_world_mm) <= 5.0:
                return dict(ok=True, refined_target_mm=refined, valid_hits=valid_na_hits, total_rays=total_rays)
    return dict(ok=False, refined_target_mm=est_target_world_mm, valid_hits=valid_na_hits, total_rays=total_rays)


# =============================================================================
# 7. Unified World-Space Mitsuba 3 Physical Renderer (5MP RGB, 5MP Stokes, 640x512 LWIR)
# =============================================================================

class WorldMitsubaStage:
    """Renders calibrated wrist cameras directly in 6-DoF Robot World coordinates (mm)
    using Mitsuba 3 `thinlens` optics across RGB, Polarized Stokes, and LWIR 8-14um."""

    def __init__(self, cache_dir: str, pad: FlankCharucoWorkstationPad):
        import mitsuba as mi
        self.mi = mi
        self.cache_dir = cache_dir
        self.pad = pad
        os.makedirs(cache_dir, exist_ok=True)

    @staticmethod
    def cam_to_world_mm_from_pose(C_W_m: np.ndarray, R_W_to_cam: np.ndarray) -> np.ndarray:
        return cam_to_world_from_rig(C_W_m, R_W_to_cam)

    def render_sensor_views(
        self,
        deformed_world_mesh_mm: trimesh.Trimesh,
        cams_world: list[PinholeCam],
        modality: str,                      # "rgb", "polarized", "lwir"
        bench_mode: str = "charuco_pad",    # "charuco_pad", "low_contrast", "clutter_shelf"
        liquid_world_mesh_mm: trimesh.Trimesh | None = None,
        foam_world_mesh_mm: trimesh.Trimesh | None = None,
        occluder_cfg: dict | None = None,
        tool_tip_world_mm: np.ndarray | None = None,
        focus_dist_mm: float = 285.0,
        spp: int = 24,
        seed: int = 10,
    ) -> list[np.ndarray]:
        """Render N camera views in physical World space with Mitsuba `thinlens` depth-of-field."""
        mi = self.mi
        is_pol = (modality == "polarized")
        is_lwir = (modality == "lwir")

        target_var = "llvm_ad_mono_polarized" if is_pol else "llvm_ad_rgb"
        if mi.variant() != target_var:
            mi.set_variant(target_var)

        if is_lwir:
            W, H, fx = 640, 512, 758.33       # 12um pitch, f=9.1mm Ge lens
            ap_radius_mm = 4.55               # 9.1mm F/1.0 Germanium LWIR lens entrance pupil!
        else:
            W, H, fx = 2448, 2048, 2320.0     # 3.45um pitch, f=8.0mm C-mount 5MP lens
            ap_radius_mm = 1.25               # 8.0mm F/3.2 industrial lens entrance pupil!

        fov_x_deg = float(2.0 * np.degrees(np.arctan(0.5 * W / fx)))

        v_path = os.path.join(self.cache_dir, f"stage_vessel_{modality}.obj")
        deformed_world_mesh_mm.export(v_path)

        def val(rgb_list: list[float], mono_v: float | None = None) -> dict:
            if is_pol:
                mv = float(np.mean(rgb_list)) if mono_v is None else mono_v
                return {"type": "uniform", "value": mv}
            return {"type": "rgb", "value": rgb_list}

        sc_dict: dict = {
            "type": "scene",
            "integrator": (
                {"type": "stokes", "integrator": {"type": "path", "max_depth": 10}}
                if is_pol else
                {"type": "path", "max_depth": 4 if is_lwir else 12}
            ),
        }

        # Environment & realistic lab area lighting
        if is_lwir:
            sc_dict["env"] = {"type": "constant", "radiance": val([0.16, 0.16, 0.16])}
        elif bench_mode == "low_contrast":
            sc_dict["env"] = {"type": "constant", "radiance": val([0.78, 0.79, 0.80], 0.79)}
            T_l = np.eye(4)
            T_l[:3, 3] = np.array([580.0, 40.0, 520.0])
            sc_dict["key_light"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_l @ np.diag([240.0, 240.0, 1.0, 1.0])),
                "emitter": {"type": "area", "radiance": val([1.9, 1.9, 1.9], 1.9)},
            }
        else:
            sc_dict["env"] = {"type": "constant", "radiance": val([0.42, 0.44, 0.46], 0.44)}
            T_l1 = np.eye(4)
            T_l1[:3, 3] = np.array([570.0, 90.0, 560.0])
            sc_dict["key_light"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_l1 @ np.diag([220.0, 220.0, 1.0, 1.0])),
                "emitter": {"type": "area", "radiance": val([3.5, 3.5, 3.4], 3.5)},
            }
            # Secondary specular side strip light (triggers realistic highlight blooming on curved glass!)
            T_l2 = np.eye(4)
            T_l2[:3, 3] = np.array([460.0, -240.0, 290.0])
            sc_dict["side_glare"] = {
                "type": "sphere",
                "to_world": mi.ScalarTransform4f(T_l2 @ np.diag([38.0, 38.0, 38.0, 1.0])),
                "emitter": {"type": "area", "radiance": val([4.8, 4.8, 4.9], 4.8)},
            }

        # Underlying full lab tabletop at Z_world = -0.3 mm (so workstation pad sits on a real lab bench, not floating in mid-air!)
        T_table = np.eye(4)
        T_table[:3, 3] = np.array([870.0, 0.0, -0.3])
        T_table_scaled = T_table @ np.diag([680.0, 520.0, 1.0, 1.0])
        if is_lwir:
            sc_dict["lab_table"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_table_scaled),
                "bsdf": {"type": "diffuse", "reflectance": val([0.88, 0.88, 0.88])},
                "emitter": {"type": "area", "radiance": val([0.82, 0.82, 0.82])},
            }
        elif bench_mode == "low_contrast":
            sc_dict["lab_table"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_table_scaled),
                "bsdf": {"type": "diffuse", "reflectance": val([0.76, 0.77, 0.78], 0.77)},
            }
        else:
            # Match linear reflectance of sRGB [96, 108, 104] matte pad so pad seam has zero cliff!
            sc_dict["lab_table"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_table_scaled),
                "bsdf": {"type": "diffuse", "reflectance": val([0.118, 0.151, 0.139], 0.136)},
            }

        # Workstation Bench Pad at Z_world = 0, centered at [600, 0, 0] mm (UR5e kinematic sweet spot!)
        T_pad = np.eye(4)
        T_pad[:3, 3] = np.array([600.0, 0.0, 0.0])
        T_pad_scaled = T_pad @ np.diag([self.pad.HALF_X_MM, self.pad.HALF_Y_MM, 1.0, 1.0])

        if is_lwir:
            if bench_mode in ("charuco_pad", "clutter_shelf"):
                sc_dict["bench"] = {
                    "type": "rectangle",
                    "to_world": mi.ScalarTransform4f(T_pad_scaled),
                    "bsdf": {"type": "diffuse", "reflectance": {"type": "bitmap", "filename": self.pad.lwir_tex_path}},
                    "emitter": {"type": "area", "radiance": {"type": "bitmap", "filename": self.pad.lwir_tex_path}},
                }
            else:
                sc_dict["bench"] = {
                    "type": "rectangle",
                    "to_world": mi.ScalarTransform4f(T_pad @ np.diag([360.0, 260.0, 1.0, 1.0])),
                    "bsdf": {"type": "diffuse", "reflectance": val([0.92, 0.92, 0.92])},
                    "emitter": {"type": "area", "radiance": val([0.85, 0.85, 0.85])},
                }
        elif bench_mode == "low_contrast":
            # Pale fume-hood floor WITH flank ChArUco strips outside central pale white corridor!
            # Keep flank calibration strips while making central corridor + back wall bright pale gray-white (0.77)!
            T_pale_wall = np.eye(4)
            T_pale_wall[:3, :3] = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
            T_pale_wall[:3, 3] = np.array([740.0, 0.0, 140.0])
            sc_dict["pale_backwall"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_pale_wall @ np.diag([160.0, 260.0, 1.0, 1.0])),
                "bsdf": {"type": "diffuse", "reflectance": val([0.77, 0.78, 0.79], 0.78)},
            }
            sc_dict["bench"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_pad_scaled),
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {"type": "bitmap", "filename": self.pad.pale_tex_path, "filter_type": "bilinear"},
                },
            }
        else:
            sc_dict["bench"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_pad_scaled),
                "bsdf": {
                    "type": "diffuse",
                    "reflectance": {"type": "bitmap", "filename": self.pad.rgb_tex_path, "filter_type": "bilinear"},
                },
            }

        # Optional high-contrast vertical background clutter stripes behind the vessel (X_W ~ 695 mm)
        if bench_mode == "clutter_shelf":
            for k_s in range(8):
                T_blk = np.eye(4)
                T_blk[:3, 3] = np.array([695.0, (k_s - 3.5) * 23.0, 82.0])
                col = [0.89, 0.87, 0.83] if (k_s % 2 == 0) else [0.08, 0.12, 0.22]
                if is_lwir:
                    col = [0.78, 0.78, 0.78] if (k_s % 2 == 0) else [0.68, 0.68, 0.68]
                sc_dict[f"stripe_{k_s}"] = {
                    "type": "cube",
                    "to_world": mi.ScalarTransform4f(T_blk @ np.diag([5.0, 11.0, 85.0, 1.0])),
                    "bsdf": {"type": "diffuse", "reflectance": val(col)},
                }

        # Deformed Borosilicate Glassware: Dielectric (n=1.52) in Visible/Polarized vs Opaque (eps=0.92) in LWIR!
        if is_lwir:
            sc_dict["vessel"] = {
                "type": "obj",
                "filename": v_path,
                "bsdf": {
                    "type": "roughplastic",
                    "diffuse_reflectance": val([0.07, 0.07, 0.07]),
                    "int_ior": 1.52,
                    "alpha": 0.15,
                },
            }
        else:
            sc_dict["vessel"] = {
                "type": "obj",
                "filename": v_path,
                "bsdf": {"type": "dielectric", "int_ior": 1.52, "ext_ior": 1.0},
            }

        # Optional Clear Water Fill + Curved Capillary Meniscus (IOR = 1.333; physically blocked in LWIR!)
        if liquid_world_mesh_mm is not None and not is_lwir:
            l_path = os.path.join(self.cache_dir, f"stage_liq_{modality}.obj")
            liquid_world_mesh_mm.export(l_path)
            sc_dict["liquid"] = {
                "type": "obj",
                "filename": l_path,
                "bsdf": {"type": "dielectric", "int_ior": 1.333, "ext_ior": 1.0},
            }

        # Optional Turbid Frothy Foam / Interior Condensation Collar (physically blocked by opaque outer glass in LWIR!)
        if foam_world_mesh_mm is not None and not is_lwir:
            f_path = os.path.join(self.cache_dir, f"stage_foam_{modality}.obj")
            foam_world_mesh_mm.export(f_path)
            sc_dict["foam"] = {
                "type": "obj",
                "filename": f_path,
                "bsdf": {
                    "type": "roughplastic",
                    "diffuse_reflectance": val([0.84, 0.85, 0.82], 0.84),
                    "int_ior": 1.38,
                    "alpha": 0.35,
                },
            }

        # Optional Foreground Occluder (clamp blocking ~40% of rim)
        if occluder_cfg is not None:
            T_occ = np.eye(4)
            T_occ[:3, 3] = np.asarray(occluder_cfg["pos_world_mm"], dtype=np.float64)
            sz = np.asarray(occluder_cfg["size_mm"], dtype=np.float64)
            sc_dict["occluder"] = {
                "type": "cube",
                "to_world": mi.ScalarTransform4f(T_occ @ np.diag([sz[0], sz[1], sz[2], 1.0])),
                "bsdf": {"type": "diffuse", "reflectance": val([0.16, 0.20, 0.25], 0.19)},
            }

        # Optional Wrist Tool Micro-Fiducial Marker in FOV:
        # Flat 6mm matte-black backing plate 4.8 mm BEHIND the 2.0 mm emitter sphere (zero stereo occlusion,
        # crisp bullseye contrast even against pure-white fume-hood backwalls!)
        if tool_tip_world_mm is not None:
            p_t = np.asarray(tool_tip_world_mm, dtype=np.float64)
            mid_cam = np.mean([c.C_rig * 1e3 for c in cams_world[:2]], axis=0)
            cam_dir = mid_cam - p_t
            cam_dir /= np.linalg.norm(cam_dir) + 1e-9
            R_plate = frame_from_axis_yaw(cam_dir, 0.0)
            T_bg = np.eye(4)
            T_bg[:3, :3] = R_plate
            T_bg[:3, 3] = p_t - cam_dir * 4.8
            sc_dict["tool_collar_dark"] = {
                "type": "rectangle",
                "to_world": mi.ScalarTransform4f(T_bg @ np.diag([5.8, 5.8, 1.0, 1.0])),
                "bsdf": {"type": "diffuse", "reflectance": val([0.02, 0.02, 0.02], 0.02)},
            }
            T_t = np.eye(4)
            T_t[:3, 3] = p_t
            if is_pol:
                sc_dict["tool_tip"] = {
                    "type": "sphere",
                    "to_world": mi.ScalarTransform4f(T_t @ np.diag([2.0, 2.0, 2.0, 1.0])),
                    "bsdf": {"type": "diffuse", "reflectance": val([0.98, 0.98, 0.98], 0.98)},
                    "emitter": {"type": "area", "radiance": val([3.2, 3.2, 3.2], 3.2)},
                }
            elif is_lwir:
                sc_dict["tool_tip"] = {
                    "type": "sphere",
                    "to_world": mi.ScalarTransform4f(T_t @ np.diag([2.2, 2.2, 2.2, 1.0])),
                    "emitter": {"type": "area", "radiance": val([1.95, 1.95, 1.95])},
                }
            else:
                sc_dict["tool_tip"] = {
                    "type": "sphere",
                    "to_world": mi.ScalarTransform4f(T_t @ np.diag([2.0, 2.0, 2.0, 1.0])),
                    "bsdf": {"type": "diffuse", "reflectance": val([0.95, 0.10, 0.06])},
                    "emitter": {"type": "area", "radiance": val([1.20, 0.03, 0.02])},
                }

        outputs = []
        for idx, cam in enumerate(cams_world):
            T_c2w = self.cam_to_world_mm_from_pose(cam.C_rig, cam.R_rig_to_cam)
            s_i = dict(sc_dict)
            s_i["sensor"] = {
                "type": "thinlens",
                "fov": fov_x_deg,
                "fov_axis": "x",
                "aperture_radius": ap_radius_mm,
                "focus_distance": focus_dist_mm,
                "near_clip": 15.0,
                "far_clip": 4000.0,
                "to_world": mi.ScalarTransform4f(T_c2w),
                "film": {
                    "type": "hdrfilm",
                    "width": W,
                    "height": H,
                    "rfilter": {"type": "box"},
                },
                "sampler": {"type": "independent", "sample_count": spp},
            }
            sc = mi.load_dict(s_i)
            raw = np.array(mi.render(sc, seed=seed + idx * 19), dtype=np.float32)
            outputs.append(raw)

        return outputs
