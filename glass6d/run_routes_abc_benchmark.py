"""Head-to-Head High-Fidelity Hardware Simulation Benchmark for Routes A / B / C
(Task #Computer-Vision:#48).

Compares 5 end-to-end configurations on identical deformed 3D glassware & 6-DoF UR5e robot scenes:
  1. Route_A_OpenLoop   : 5MP RGB Stereo (IMX250LQR) + Nominal Calibration + 6-DoF Open-Loop IK
  2. Route_A_ClosedLoop : 5MP RGB Stereo + Flank ChArUco Live Cal + Wrist dY + Closed-Loop Tool-in-Frame Servo
  3. Route_B_Polarsens  : 5MP Polarization Stereo (IMX250MZR 2x2 wire-grid mosaic) + ChArUco + Wrist dY + Servo
  4. Route_C1_LWIR_Only : Dual 640x512 Uncooled LWIR 8-14um (F/1.0 Ge, 50mK NETD) + Thermal Pad + Wrist dY + Servo
  5. Route_C2_Hybrid    : 5MP RGB Stereo + Single 640x512 LWIR Opaque Gate + Servo + Chromatic Confocal (+-24 deg NA)
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
sys.path.insert(0, BASE_DIR)

from hw_sim_testbed import (
    AdaptiveMultiModalSolver,
    FlankCharucoWorkstationPad,
    IndustrialSensorSimulator,
    SixDofRobotCell,
    WorldMitsubaStage,
    deform_vessel_realistic_mm,
    detect_tool_fiducial_multimodal,
    simulate_chromatic_confocal_scan,
)
from solver import PinholeCam, ViewObservation, frame_from_axis_yaw
from vessels import (
    GlassMeshModel,
    make_erlenmeyer_flask_mm,
    make_graduated_cylinder_mm,
    make_liquid_meniscus_mesh_mm,
    make_volumetric_flask_mm,
)

OUT_DIR = os.path.join(BASE_DIR, "results_abc")
os.makedirs(OUT_DIR, exist_ok=True)


def make_foam_collar_mesh_mm(vessel: GlassMeshModel, fill_f: float = 0.86) -> trimesh.Trimesh:
    """Create a frothy turbid internal foam + wall condensation ring near 80-92% height."""
    H_mm = vessel.H * 1e3
    z_bot_mm = -vessel.origin_h * 1e3 + (fill_f - 0.12) * H_mm
    z_top_mm = -vessel.origin_h * 1e3 + fill_f * H_mm
    z_mid_m = 0.5 * (z_bot_mm + z_top_mm) * 1e-3 + vessel.origin_h
    r_in_mm = max(float(np.interp(z_mid_m, vessel.z_prof, vessel.r_prof) * 1e3) - 1.85, 4.0)
    cyl = trimesh.creation.cylinder(radius=r_in_mm, height=(z_top_mm - z_bot_mm), sections=64)
    cyl.apply_translation([0.0, 0.0, 0.5 * (z_bot_mm + z_top_mm)])
    return cyl


def build_world_cams_for_q(
    robot: SixDofRobotCell,
    q_phys: np.ndarray,
    W: int,
    H: int,
    fx: float,
) -> tuple[list[PinholeCam], np.ndarray, np.ndarray, np.ndarray]:
    """Return ([camL_world_true, camR_world_true], T_W_CL_true, p_fid_W_true_m, p_tcp_W_true_m)."""
    T_W_CL_true, p_fid_W, p_tcp_W = robot.true_camera_fid_tcp_world(q_phys)
    R_CL2W = T_W_CL_true[:3, :3]
    R_W2CL = R_CL2W.T
    C_L_W = T_W_CL_true[:3, 3]
    C_R_W = C_L_W + R_CL2W @ np.array([robot.baseline_m, 0.0, 0.0])
    R_W2CR = robot.R_R_drift @ R_W2CL
    cams = [
        PinholeCam(fx, fx, W * 0.5, H * 0.5, R_W2CL, C_L_W),
        PinholeCam(fx, fx, W * 0.5, H * 0.5, R_W2CR, C_R_W),
    ]
    return cams, T_W_CL_true, p_fid_W, p_tcp_W


def make_vessel_hull_and_occ_masks(
    H: int,
    W: int,
    cam_rig: PinholeCam,
    nom_model: GlassMeshModel,
    coarse_rim_rig: np.ndarray,
    coarse_up_rig: np.ndarray,
    p_fid_rig_m: np.ndarray | None,
    occ_corners_rig_m: np.ndarray | None,
    lwir_rim_mask_L: np.ndarray | None = None,
    is_left: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build coarse segmentation mask (or LWIR-guided opaque mask on Left view of Hybrid C2)
    plus foreground occluder / wrist-tool-fiducial exclusion mask."""
    if lwir_rim_mask_L is not None and is_left:
        m_v = cv2.resize(lwir_rim_mask_L.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    else:
        P_surf = (
            nom_model.V[::4] @ frame_from_axis_yaw(coarse_up_rig, 0.0).T
            + (coarse_rim_rig - coarse_up_rig * nom_model.origin_h)
        )
        uv_h = np.round(cam_rig.project(P_surf)).astype(np.int32)
        m_v = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(m_v, cv2.convexHull(uv_h), 255)

    m_occ = np.zeros((H, W), dtype=np.uint8)
    if p_fid_rig_m is not None:
        uv_t = np.round(cam_rig.project(p_fid_rig_m[None, :])[0]).astype(int)
        r_px = max(7, int(round(0.0075 * cam_rig.fx)))
        if 0 <= uv_t[0] < W and 0 <= uv_t[1] < H:
            cv2.circle(m_occ, (int(uv_t[0]), int(uv_t[1])), r_px, 255, -1)

    if occ_corners_rig_m is not None:
        uv_o = np.round(cam_rig.project(occ_corners_rig_m)).astype(np.int32)
        cv2.fillConvexPoly(m_occ, cv2.convexHull(uv_o), 255)

    return m_v > 0, m_occ > 0


def extract_lwir_opaque_mask(img_lwir: np.ndarray, cam_lwir: PinholeCam, nom_model: GlassMeshModel, coarse_rim: np.ndarray, coarse_up: np.ndarray) -> np.ndarray:
    """Extract clean opaque outer-glass mask from single 640x512 LWIR frame (immune to water meniscus & foam!)."""
    H, W = img_lwir.shape[:2]
    gray = img_lwir[:, :, 0].astype(np.float32)
    P_surf = nom_model.V[::4] @ frame_from_axis_yaw(coarse_up, 0.0).T + (coarse_rim - coarse_up * nom_model.origin_h)
    uv_h = np.round(cam_lwir.project(P_surf)).astype(np.int32)
    roi = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(uv_h), 255)
    roi = cv2.dilate(roi, np.ones((19, 19), np.uint8))
    if not (roi > 0).any():
        return roi > 0
    # In LWIR (warm background / cool opaque glass OR hot glass / cool background), Otsu inside ROI cleanly separates opaque glass!
    vals = gray[roi > 0].astype(np.uint8)
    th_val, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Check whether glass interior is darker or brighter than surrounding border
    border = cv2.dilate(roi, np.ones((15, 15), np.uint8)) - roi
    bg_med = float(np.median(gray[border > 0])) if (border > 0).any() else float(np.median(gray))
    in_med = float(np.median(gray[roi > 0]))
    if in_med < bg_med:
        raw = ((gray <= float(th_val) + 6.0) & (roi > 0)).astype(np.uint8) * 255
    else:
        raw = ((gray >= float(th_val) - 6.0) & (roi > 0)).astype(np.uint8) * 255
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(raw)
    if num_l > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return lbls == best
    return raw > 0


def evaluate_single_scene_all_routes(
    scene_cfg: dict,
    pad: FlankCharucoWorkstationPad,
    stage: WorldMitsubaStage,
    sensor: IndustrialSensorSimulator,
    rng: np.random.Generator,
    save_vis_prefix: str | None = None,
) -> dict:
    """Run all 5 end-to-end pipelines on a single physical deformed-glassware + 6-DoF robot scene."""
    robot = SixDofRobotCell(rng)
    nom_mesh_mm: trimesh.Trimesh = scene_cfg["nom_mesh_mm"]
    nom_model: GlassMeshModel = scene_cfg["nom_model"]
    target_kind: str = scene_cfg["target_kind"]       # "rim" or "grasp"
    use_3view: bool = scene_cfg["use_3view"]
    bench_mode: str = scene_cfg["bench_mode"]
    lwir_dt_k: float = scene_cfg.get("lwir_dt_k", 5.5)
    asym_amp_mm: float = scene_cfg.get("asym_amp_mm", 0.44)
    tol_scale: float = scene_cfg.get("tol_scale", 1.0)

    # 1. Generate physically deformed blown-glass specimen resting on bench Z_W = 0
    spec = deform_vessel_realistic_mm(nom_mesh_mm, nom_model, rng, tol_scale=tol_scale, asym_amp_mm=asym_amp_mm)
    yaw_gt = float(rng.uniform(-np.pi, np.pi))
    Rz = np.array([[np.cos(yaw_gt), -np.sin(yaw_gt), 0.0], [np.sin(yaw_gt), np.cos(yaw_gt), 0.0], [0.0, 0.0, 1.0]])
    xy_shift_mm = np.array([float(rng.uniform(588.0, 614.0)), float(rng.uniform(-10.0, 10.0)), -spec.bottom_z_local_mm])

    world_mesh_mm = trimesh.Trimesh(spec.mesh_mm.vertices @ Rz.T + xy_shift_mm, spec.mesh_mm.faces, process=False)
    rim_gt_W_m = (Rz @ spec.rim_centroid_local_mm + xy_shift_mm) * 1e-3
    grasp_gt_W_m = (Rz @ spec.grasp_centroid_local_mm + xy_shift_mm) * 1e-3

    # Physical robot TCP goal in World space:
    # - For rim pipetting: 16.0 mm directly above true deformed rim centroid (+Z_W)
    # - For body grasp: 42.0 mm pre-grasp standoff in front of true 35%-height body centroid (-X_W)
    goal_offset_W_m = np.array([0.0, 0.0, 0.016]) if target_kind == "rim" else np.array([-0.042, 0.0, 0.0])
    anchor_gt_W_m = rim_gt_W_m if target_kind == "rim" else grasp_gt_W_m
    tcp_goal_gt_W_m = anchor_gt_W_m + goal_offset_W_m

    liq_world_mm = None
    if scene_cfg.get("liquid_fill") is not None:
        lm = make_liquid_meniscus_mesh_mm(nom_model, fill_fraction=float(scene_cfg["liquid_fill"]), meniscus_rise_mm=1.65)
        lm_v = (lm.vertices * np.array([spec.sr_true, spec.sr_true, spec.sh_true])) @ Rz.T + xy_shift_mm
        liq_world_mm = trimesh.Trimesh(lm_v, lm.faces, process=False)

    foam_world_mm = None
    if scene_cfg.get("foam_fill") is not None:
        fm = make_foam_collar_mesh_mm(nom_model, fill_f=float(scene_cfg["foam_fill"]))
        fm_v = (fm.vertices * np.array([spec.sr_true, spec.sr_true, spec.sh_true])) @ Rz.T + xy_shift_mm
        foam_world_mm = trimesh.Trimesh(fm_v, fm.faces, process=False)

    occ_cfg = None
    occ_corners_W_m = None
    if scene_cfg.get("has_occluder", False):
        side_s = 1.0 if (scene_cfg["idx"] % 2 == 0) else -1.0
        occ_pos_mm = rim_gt_W_m * 1e3 + np.array([-26.0, side_s * 21.0, -4.0])
        occ_sz_mm = np.array([12.0, 18.0, 34.0])
        occ_cfg = dict(pos_world_mm=occ_pos_mm, size_mm=occ_sz_mm)
        occ_corners_W_m = np.array([
            occ_pos_mm + np.array([sx, sy, sz]) * occ_sz_mm
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
        ]) * 1e-3

    # 2. Move 6-DoF UR5e arm to Survey Configuration q0 (and optional Wrist Orthogonal Move q0v)
    elev_deg = float(scene_cfg["elev_deg"])
    dist_m = float(scene_cfg.get("dist_m", 0.290))
    el = np.radians(elev_deg)
    fwd0 = np.array([np.cos(el), 0.0, -np.sin(el)]); fwd0 /= np.linalg.norm(fwd0)
    right0 = np.cross(fwd0, np.array([0.0, 0.0, 1.0])); right0 /= np.linalg.norm(right0)
    down0 = np.cross(fwd0, right0)
    C_L0_des = rim_gt_W_m - dist_m * fwd0 - 0.050 * right0
    T_W_CL0_des = np.eye(4); T_W_CL0_des[:3, :3] = np.column_stack([right0, down0, fwd0]); T_W_CL0_des[:3, 3] = C_L0_des
    q0 = robot.move_arm(robot.nom_flange_for_camL(T_W_CL0_des), np.zeros(6), rng)

    q0v = None
    if use_3view:
        # Command wrist 60 mm upward (-Y_cam) + 50 mm centered (+X_cam) via controller's NOMINAL IK!
        T_WF0_nom = robot.fk(q0, use_true=False)
        T_W_CL0_nom = T_WF0_nom @ robot.T_F2CL_nom
        T_W_CLv_des = T_W_CL0_nom.copy()
        T_W_CLv_des[:3, 3] += T_W_CL0_nom[:3, :3] @ np.array([0.050, -0.060, 0.0])
        q0v = robot.move_arm(robot.nom_flange_for_camL(T_W_CLv_des), q0, rng)

    # Shared coarse initial localization perturbation in q0 Left-camera frame (+-7.5 mm, +-2.5 deg)
    T_W_CL0_true, p_fid0_W_true, _ = robot.true_camera_fid_tcp_world(q0)
    R_W2CL0_true = T_W_CL0_true[:3, :3].T
    C_L0_true = T_W_CL0_true[:3, 3]
    rim_gt_CL0 = R_W2CL0_true @ (rim_gt_W_m - C_L0_true)
    up_gt_CL0 = R_W2CL0_true @ np.array([0.0, 0.0, 1.0])
    coarse_rim_CL0 = rim_gt_CL0 + rng.uniform(-0.0075, 0.0075, 3)
    F_up0 = frame_from_axis_yaw(up_gt_CL0, 0.0)
    dt_ang = np.radians(rng.uniform(-2.5, 2.5, 2))
    coarse_up_CL0 = up_gt_CL0 + F_up0[:, 0] * dt_ang[0] + F_up0[:, 1] * dt_ang[1]
    coarse_up_CL0 /= np.linalg.norm(coarse_up_CL0)

    occ_CL0 = (occ_corners_W_m - C_L0_true[None, :]) @ R_W2CL0_true.T if occ_corners_W_m is not None else None

    # Helper to render & sensor-process survey views (q0 + optional q0v) for a given modality
    def capture_survey(mod: str, W: int, H: int, fx: float, spp: int = 24):
        cams_W, _, p_fid_W, _ = build_world_cams_for_q(robot, q0, W, H, fx)
        if q0v is not None:
            cams_v, _, _, _ = build_world_cams_for_q(robot, q0v, W, H, fx)
            cams_W.append(cams_v[0])
        raws = stage.render_sensor_views(
            world_mesh_mm, cams_W, modality=mod, bench_mode=bench_mode,
            liquid_world_mesh_mm=liq_world_mm, foam_world_mesh_mm=foam_world_mm,
            occluder_cfg=occ_cfg, tool_tip_world_mm=p_fid_W * 1e3,
            focus_dist_mm=285.0, spp=spp, seed=100 + scene_cfg["idx"] * 7,
        )
        imgs, dolps = [], []
        for r in raws:
            if mod == "rgb":
                imgs.append(sensor.process_imx250_rgb_5mp(r, fx, rng))
                dolps.append(None)
            elif mod == "polarized":
                im, dp = sensor.process_imx250mzr_pol_5mp(r, fx, rng)
                imgs.append(im); dolps.append(dp)
            else:
                imgs.append(sensor.process_boson640_lwir(r, fx, rng, delta_t_kelvin=lwir_dt_k))
                dolps.append(None)
        return imgs, dolps, raws

    # Capture all 3 physical modalities at Survey Pose q0 (+ q0v if active)
    imgs_rgb, _, _ = capture_survey("rgb", 2448, 2048, 2320.0, spp=16)
    imgs_pol, dolps_pol, raws_pol = capture_survey("polarized", 2448, 2048, 2320.0, spp=16)
    imgs_lwir, _, _ = capture_survey("lwir", 640, 512, 758.33, spp=16)

    if save_vis_prefix is not None:
        cv2.imwrite(os.path.join(OUT_DIR, f"{save_vis_prefix}_rgb_L.jpg"), cv2.cvtColor(cv2.resize(imgs_rgb[0], (1224, 1024)), cv2.COLOR_RGB2BGR))
        dp_vis = np.clip(dolps_pol[0] / 0.48 * 255.0, 0, 255).astype(np.uint8)
        dp_col = cv2.applyColorMap(cv2.resize(dp_vis, (1224, 1024)), cv2.COLORMAP_VIRIDIS)
        cv2.imwrite(os.path.join(OUT_DIR, f"{save_vis_prefix}_pol_dolp_L.jpg"), dp_col)
        lw_col = cv2.applyColorMap(imgs_lwir[0][:, :, 0], cv2.COLORMAP_MAGMA)
        cv2.imwrite(os.path.join(OUT_DIR, f"{save_vis_prefix}_lwir_L.jpg"), lw_col)

    # Nominal rig cameras in q0 Left-camera frame (controller does NOT know R_R_drift or DH errors!)
    def make_nom_rig_cams(W: int, H: int, fx: float):
        cL = PinholeCam(fx, fx, W * 0.5, H * 0.5, np.eye(3), np.zeros(3))
        cR = PinholeCam(fx, fx, W * 0.5, H * 0.5, np.eye(3), np.array([robot.baseline_m, 0.0, 0.0]))
        cV = None
        if q0v is not None:
            T_CL0_nom = robot.fk(q0, False) @ robot.T_F2CL_nom
            T_CLv_nom = robot.fk(q0v, False) @ robot.T_F2CL_nom
            T_0_from_v = np.linalg.inv(T_CL0_nom) @ T_CLv_nom
            cV = PinholeCam(fx, fx, W * 0.5, H * 0.5, T_0_from_v[:3, :3].T, T_0_from_v[:3, 3])
        return cL, cR, cV

    # Execute survey solve + open-loop move q1 + closed-loop re-rendered servo move q2 for a modality:
    def run_modality_closed_loop(
        route_name: str,
        mod: str,
        imgs0: list[np.ndarray],
        dolps0: list[np.ndarray | None],
        W: int,
        H: int,
        fx: float,
        use_live_cal: bool = True,
        do_servo: bool = True,
        lwir_mask_prior_L: np.ndarray | None = None,
        use_confocal_at_end: bool = False,
    ) -> dict:
        cL, cR_nom, cV_nom = make_nom_rig_cams(W, H, fx)
        cal = pad.live_calibrate_stereo_and_bench(imgs0[0], imgs0[1], cL, cR_nom) if use_live_cal else dict(ok=False)
        cR = cal["cam_R_calibrated"] if cal.get("ok") else cR_nom
        cV = cV_nom
        if cV_nom is not None and cal.get("ok"):
            cV = pad.calibrate_single_view_from_pad(imgs0[2], cV_nom, cal["R_pad_to_rig"], cal["t_pad_to_rig"])

        p_fid_nom_CL = np.array([0.050, -0.024, 0.215])
        p_fid0_meas = detect_tool_fiducial_multimodal(
            imgs0[0], imgs0[1], cL, cR, mod, dolps0[0], dolps0[1], p_fid_nom_CL
        )

        cams_list = [cL, cR] + ([cV] if cV is not None else [])
        obs0 = []
        for vi, cm in enumerate(cams_list):
            mv, mo = make_vessel_hull_and_occ_masks(
                H, W, cm, nom_model, coarse_rim_CL0, coarse_up_CL0,
                p_fid0_meas if p_fid0_meas is not None else p_fid_nom_CL,
                occ_CL0, lwir_rim_mask_L=lwir_mask_prior_L, is_left=(vi == 0),
            )
            obs0.append(ViewObservation(imgs0[vi], cm, mask=mv, dolp=dolps0[vi], occluder_mask=mo))

        slv = AdaptiveMultiModalSolver(nom_model, sensor_mode=mod, use_spout_3d=(not scene_cfg.get("has_occluder", False)))
        b_pl = (cal["n_bench"], cal["d_bench"]) if cal.get("ok") else None
        solve_sh = (target_kind == "grasp") and (b_pl is not None)
        pose0, info0 = slv.solve_adaptive(
            obs0, coarse_rim_CL0, b_pl[0] if solve_sh else coarse_up_CL0,
            search_box=(0.015, 5.0), bench_plane=b_pl, solve_height_from_bench=solve_sh,
        )

        # Hybrid fallback: if RGB rim on zero-contrast foam/meniscus failed trust check while LWIR prior exists,
        # solve coarse/fine directly on the 640x512 LWIR pair!
        if lwir_mask_prior_L is not None and (not info0["trusted"]):
            cL_ir, cR_ir, cV_ir = make_nom_rig_cams(640, 512, 758.33)
            cams_ir = [cL_ir, cR_ir] + ([cV_ir] if cV_ir is not None else [])
            obs_ir = []
            for vi, cm_i in enumerate(cams_ir):
                mv_i, mo_i = make_vessel_hull_and_occ_masks(512, 640, cm_i, nom_model, coarse_rim_CL0, coarse_up_CL0, p_fid_nom_CL, occ_CL0)
                obs_ir.append(ViewObservation(imgs_lwir[vi], cm_i, mask=mv_i, occluder_mask=mo_i))
            slv_ir = AdaptiveMultiModalSolver(nom_model, sensor_mode="lwir", use_spout_3d=False)
            pose_ir, info_ir = slv_ir.solve_adaptive(obs_ir, coarse_rim_CL0, coarse_up_CL0, (0.015, 5.0), bench_plane=b_pl, solve_height_from_bench=solve_sh)
            if info_ir["trusted"]:
                pose0, info0 = pose_ir, info_ir

        anchor0_CL = pose0.rim_center(nom_model) if target_kind == "rim" else pose0.body_center(nom_model, rel_h=0.35)
        anchor_gt_CL0 = R_W2CL0_true @ (anchor_gt_W_m - C_L0_true)
        cam_err_mm = float(np.linalg.norm(anchor0_CL - anchor_gt_CL0) * 1e3)

        # Step 1: Open-Loop 6-DoF Robot Move q0 -> q1 using controller's NOMINAL hand-eye & NOMINAL FK/IK!
        T_WF0_nom = robot.fk(q0, use_true=False)
        T_W_CL0_nom = T_WF0_nom @ robot.T_F2CL_nom
        anchor0_W_nom = T_W_CL0_nom[:3, :3] @ anchor0_CL + T_W_CL0_nom[:3, 3]
        tcp_goal_W_nom = anchor0_W_nom + goal_offset_W_m

        # Keep survey wrist orientation at q1 so vessel & collar fiducial remain centered in stereo FOV!
        T_WF1_cmd = robot.nom_flange_for_tool_pos(tcp_goal_W_nom, T_WF0_nom[:3, :3])
        q1 = robot.move_arm(T_WF1_cmd, q0, rng)
        _, _, p_tcp1_W_true = robot.true_camera_fid_tcp_world(q1)
        openloop_tcp_err_mm = float(np.linalg.norm(p_tcp1_W_true - tcp_goal_gt_W_m) * 1e3)

        if not do_servo:
            return dict(
                trusted=int(info0["trusted"]),
                cam_err_mm=round(cam_err_mm, 4),
                openloop_tcp_err_mm=round(openloop_tcp_err_mm, 4),
                final_tcp_err_mm=round(openloop_tcp_err_mm, 4),
                charuco_ok=int(bool(cal.get("ok"))),
            )

        # Step 2: CLOSED-LOOP RE-RENDERED TOOL-IN-FRAME VISUAL SERVO AT q1!
        # Re-render stereo cameras from TRUE physical wrist pose FK_true(q1) with physical fiducial in FOV!
        cams1_W, T_W_CL1_true, p_fid1_W_true, _ = build_world_cams_for_q(robot, q1, W, H, fx)
        raws1 = stage.render_sensor_views(
            world_mesh_mm, cams1_W, modality=mod, bench_mode=bench_mode,
            liquid_world_mesh_mm=liq_world_mm, foam_world_mesh_mm=foam_world_mm,
            occluder_cfg=occ_cfg, tool_tip_world_mm=p_fid1_W_true * 1e3,
            focus_dist_mm=285.0, spp=12, seed=300 + scene_cfg["idx"] * 11,
        )
        imgs1, dolps1 = [], []
        for r in raws1:
            if mod == "rgb":
                imgs1.append(sensor.process_imx250_rgb_5mp(r, fx, rng)); dolps1.append(None)
            elif mod == "polarized":
                im, dp = sensor.process_imx250mzr_pol_5mp(r, fx, rng); imgs1.append(im); dolps1.append(dp)
            else:
                imgs1.append(sensor.process_boson640_lwir(r, fx, rng, delta_t_kelvin=lwir_dt_k)); dolps1.append(None)

        cal1 = pad.live_calibrate_stereo_and_bench(imgs1[0], imgs1[1], cL, cR_nom)
        cR1 = cal1["cam_R_calibrated"] if cal1.get("ok") else cR

        # Detect physical collar fiducial in q1 stereo views -> deduce measured TCP in q1 Left-cam frame!
        p_fid1_CL = detect_tool_fiducial_multimodal(
            imgs1[0], imgs1[1], cL, cR1, mod, dolps1[0], dolps1[1], p_fid_nom_CL
        )
        if p_fid1_CL is None:
            p_fid1_CL = p_fid_nom_CL
        p_tcp1_meas_CL = p_fid1_CL + robot.v_fid2tcp_in_camL_nom

        # Transform initial vessel seed into q1 nominal camera frame & re-measure vessel in q1 stereo views!
        T_WF1_nom = robot.fk(q1, use_true=False)
        T_W_CL1_nom = T_WF1_nom @ robot.T_F2CL_nom
        R_W2CL1_nom = T_W_CL1_nom[:3, :3].T
        rim_seed_CL1 = R_W2CL1_nom @ ((T_W_CL0_nom[:3, :3] @ pose0.rim_center(nom_model) + T_W_CL0_nom[:3, 3]) - T_W_CL1_nom[:3, 3])
        up_seed_CL1 = R_W2CL1_nom @ np.array([0.0, 0.0, 1.0])
        occ_CL1 = (occ_corners_W_m - T_W_CL1_true[:3, 3][None, :]) @ T_W_CL1_true[:3, :3] if occ_corners_W_m is not None else None

        lwir1_mask = None
        if lwir_mask_prior_L is not None:
            cams1_ir, _, p_fid1_ir, _ = build_world_cams_for_q(robot, q1, 640, 512, 758.33)
            r1_ir = stage.render_sensor_views(
                world_mesh_mm, cams1_ir[:1], modality="lwir", bench_mode=bench_mode,
                occluder_cfg=occ_cfg, tool_tip_world_mm=p_fid1_ir * 1e3, focus_dist_mm=285.0, spp=16, seed=401 + scene_cfg["idx"],
            )[0]
            im1_ir = sensor.process_boson640_lwir(r1_ir, 758.33, rng, delta_t_kelvin=lwir_dt_k)
            cL_ir, _, _ = make_nom_rig_cams(640, 512, 758.33)
            lwir1_mask = extract_lwir_opaque_mask(im1_ir, cL_ir, nom_model, rim_seed_CL1, up_seed_CL1)

        obs1 = []
        for vi, cm1 in enumerate((cL, cR1)):
            mv1, mo1 = make_vessel_hull_and_occ_masks(
                H, W, cm1, nom_model, rim_seed_CL1, up_seed_CL1, p_fid1_CL, occ_CL1,
                lwir_rim_mask_L=lwir1_mask, is_left=(vi == 0),
            )
            obs1.append(ViewObservation(imgs1[vi], cm1, mask=mv1, dolp=dolps1[vi], occluder_mask=mo1))

        b_pl1 = (cal1["n_bench"], cal1["d_bench"]) if cal1.get("ok") else None
        # Carry over physical height scale sh from multi-view survey pose0 if q1 flank corners are zoomed past!
        pose1, info1 = slv.solve_adaptive(
            obs1, rim_seed_CL1, up_seed_CL1, search_box=(0.0045, 1.8),
            bench_plane=b_pl1, solve_height_from_bench=(target_kind == "grasp" and b_pl1 is not None),
            fast_local_refine=True,
        )
        if target_kind == "grasp" and b_pl1 is None:
            pose1.sh = pose0.sh
            pose1.base = pose1.rim_center(nom_model) - pose1.axis * (nom_model.origin_h * pose1.sh)

        # Guard: only apply q1 vessel update if q1 close-up stereo fit is well-covered AND physically consistent
        # with the stationary survey pose (< 4.2 mm shift, preventing close-range Brewster water-surface snap!)
        anchor1_CL_cand = pose1.rim_center(nom_model) if target_kind == "rim" else pose1.body_center(nom_model, rel_h=0.35)
        anchor1_W_cand = T_W_CL1_nom[:3, :3] @ anchor1_CL_cand + T_W_CL1_nom[:3, 3]
        jump_m = float(np.linalg.norm(anchor1_W_cand - anchor0_W_nom))

        if info1["trusted"] and info1["coverage"] >= 0.44 and (jump_m <= 4.2e-3 or not info0["trusted"]):
            goal_tcp1_CL = anchor1_CL_cand + (R_W2CL1_nom @ goal_offset_W_m)
            delta_CL = goal_tcp1_CL - p_tcp1_meas_CL
            delta_W_cmd = T_W_CL1_nom[:3, :3] @ delta_CL
            is_tr_final = True
        else:
            # Relative tool-fiducial correction against survey vessel estimate mapped into q1 camera frame!
            anchor0_in_CL1 = R_W2CL1_nom @ (anchor0_W_nom - T_W_CL1_nom[:3, 3])
            goal_tcp1_CL = anchor0_in_CL1 + (R_W2CL1_nom @ goal_offset_W_m)
            delta_W_cmd = T_W_CL1_nom[:3, :3] @ (goal_tcp1_CL - p_tcp1_meas_CL)
            is_tr_final = bool(info0["trusted"])

        # Clamp corrective servo micro-move to safe +-25 mm trust box
        delta_W_cmd = np.clip(delta_W_cmd, -0.025, 0.025)
        p_tcp1_W_nom = T_WF1_nom[:3, :3] @ robot.p_tool_F_nom + T_WF1_nom[:3, 3]
        T_WF2_cmd = robot.nom_flange_for_tool_pos(p_tcp1_W_nom + delta_W_cmd, T_WF1_nom[:3, :3])
        q2 = robot.move_arm(T_WF2_cmd, q1, rng)
        _, _, p_tcp2_W_true = robot.true_camera_fid_tcp_world(q2)

        # Optional Step 3 (Route C2 Hybrid): Non-contact Chromatic Confocal Optical Probe micro-scan (+-24 deg specular NA cone!)
        conf_ok = 0
        conf_hits = 0
        if use_confocal_at_end:
            # Probe is mounted at a known 15 mm calibrated offset beside the TCP on the same tool head!
            est_anchor_at_q2_mm = (p_tcp2_W_true - goal_offset_W_m) * 1e3
            r_scan_mm = (nom_model.R_lip if target_kind == "rim" else float(np.interp(0.35 * nom_model.H, nom_model.z_prof, nom_model.r_prof))) * 1e3 * pose0.sr
            conf_res = simulate_chromatic_confocal_scan(
                world_mesh_mm, est_anchor_at_q2_mm, np.array([0.0, 0.0, 1.0]),
                r_scan_mm, target_kind, rng, max_na_deg=24.0,
            )
            conf_ok = int(conf_res["ok"])
            conf_hits = int(conf_res["valid_hits"])
            if conf_res["ok"]:
                corr_W_m = (conf_res["refined_target_mm"] * 1e-3 + goal_offset_W_m) - p_tcp2_W_true
                corr_W_m = np.clip(corr_W_m, -0.008, 0.008)
                T_WF2_nom = robot.fk(q2, use_true=False)
                p_tcp2_W_nom = T_WF2_nom[:3, :3] @ robot.p_tool_F_nom + T_WF2_nom[:3, 3]
                T_WF3_cmd = robot.nom_flange_for_tool_pos(p_tcp2_W_nom + corr_W_m, T_WF2_nom[:3, :3])
                q3 = robot.move_arm(T_WF3_cmd, q2, rng)
                _, _, p_tcp2_W_true = robot.true_camera_fid_tcp_world(q3)
                is_tr_final = True

        final_tcp_err_mm = float(np.linalg.norm(p_tcp2_W_true - tcp_goal_gt_W_m) * 1e3)
        return dict(
            trusted=int(is_tr_final),
            cam_err_mm=round(cam_err_mm, 4),
            openloop_tcp_err_mm=round(openloop_tcp_err_mm, 4),
            final_tcp_err_mm=round(final_tcp_err_mm, 4),
            charuco_ok=int(bool(cal.get("ok"))),
            confocal_ok=conf_ok,
            confocal_hits=conf_hits,
        )

    # Extract single-LWIR opaque glass mask for Route C2 (Hybrid)
    cL_ir0, _, _ = make_nom_rig_cams(640, 512, 758.33)
    lwir_mask0_L = extract_lwir_opaque_mask(imgs_lwir[0], cL_ir0, nom_model, coarse_rim_CL0, coarse_up_CL0)

    res_A_open = run_modality_closed_loop(
        "A_OpenLoop", "rgb", imgs_rgb, [None] * len(imgs_rgb), 2448, 2048, 2320.0,
        use_live_cal=False, do_servo=False,
    )
    res_A_closed = run_modality_closed_loop(
        "A_ClosedLoop", "rgb", imgs_rgb, [None] * len(imgs_rgb), 2448, 2048, 2320.0,
        use_live_cal=True, do_servo=True,
    )
    res_B_pol = run_modality_closed_loop(
        "B_Polarsens", "polarized", imgs_pol, dolps_pol, 2448, 2048, 2320.0,
        use_live_cal=True, do_servo=True,
    )
    res_C1_lwir = run_modality_closed_loop(
        "C1_LWIR_Only", "lwir", imgs_lwir, [None] * len(imgs_lwir), 640, 512, 758.33,
        use_live_cal=True, do_servo=True,
    )
    res_C2_hyb = run_modality_closed_loop(
        "C2_Hybrid", "rgb", imgs_rgb, [None] * len(imgs_rgb), 2448, 2048, 2320.0,
        use_live_cal=True, do_servo=True, lwir_mask_prior_L=lwir_mask0_L, use_confocal_at_end=True,
    )

    return dict(
        regime=scene_cfg["regime"],
        scene_id=scene_cfg["scene_id"],
        vessel=nom_model.name,
        target_kind=target_kind,
        elev_deg=round(elev_deg, 1),
        sr_true=spec.sr_true,
        sh_true=spec.sh_true,
        ovality_mm=spec.ovality_mm,
        A_open_tcp_mm=res_A_open["final_tcp_err_mm"],
        A_cam_mm=res_A_closed["cam_err_mm"],
        A_closed_tr=res_A_closed["trusted"],
        A_closed_tcp_mm=res_A_closed["final_tcp_err_mm"],
        B_cam_mm=res_B_pol["cam_err_mm"],
        B_closed_tr=res_B_pol["trusted"],
        B_closed_tcp_mm=res_B_pol["final_tcp_err_mm"],
        C1_lwir_cam_mm=res_C1_lwir["cam_err_mm"],
        C1_lwir_tr=res_C1_lwir["trusted"],
        C1_lwir_tcp_mm=res_C1_lwir["final_tcp_err_mm"],
        C2_hyb_tr=res_C2_hyb["trusted"],
        C2_hyb_tcp_mm=res_C2_hyb["final_tcp_err_mm"],
        C2_confocal_ok=res_C2_hyb["confocal_ok"],
        C2_confocal_hits=res_C2_hyb["confocal_hits"],
    )


def build_30_benchmark_scenes(b2_mesh: trimesh.Trimesh, b2_model: GlassMeshModel, rng: np.random.Generator) -> list[dict]:
    """Construct 24 diverse physical stress scenes across 6 laboratory operating regimes (120 robot runs)."""
    scenes: list[dict] = []

    # S1: Standard Bench + 0.10 deg Thermal Drift + Non-Axisymmetric Blown Beaker (4 scenes)
    for i in range(4):
        scenes.append(dict(
            regime="S1_Standard_Drift_Blown", scene_id=f"S1_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=float(rng.uniform(22.0, 35.0)), dist_m=float(rng.uniform(0.275, 0.310)),
            use_3view=False, bench_mode="charuco_pad", lwir_dt_k=5.5,
        ))

    # S2: Zero-Contrast Pale Fume-Hood Wall + Clear Water Capillary Meniscus 81-93% (4 scenes)
    for i, fill in enumerate([0.81, 0.85, 0.89, 0.93]):
        scenes.append(dict(
            regime="S2_PaleWall_Water_Meniscus", scene_id=f"S2_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=float(rng.uniform(19.0, 32.0)), dist_m=float(rng.uniform(0.275, 0.305)),
            use_3view=False, bench_mode="low_contrast", liquid_fill=fill, lwir_dt_k=5.5,
        ))

    # S3: Shallow Fume-Hood / Shelf Viewing Angles 5.5 - 8.8 deg + Clutter Stripes + Active Wrist dY (4 scenes)
    for i, el in enumerate([5.6, 6.6, 7.7, 8.8]):
        scenes.append(dict(
            regime="S3_Shallow_Shelf_5_9deg", scene_id=f"S3_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=el, dist_m=float(rng.uniform(0.280, 0.305)),
            use_3view=True, bench_mode="clutter_shelf", lwir_dt_k=5.5,
        ))

    # S4: Heavy 40% Foreground Clamp Occlusion + Clutter Stripes + Specular Glare (4 scenes)
    for i in range(4):
        scenes.append(dict(
            regime="S4_Occlusion40_Clutter", scene_id=f"S4_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=float(rng.uniform(21.0, 33.0)), dist_m=float(rng.uniform(0.275, 0.305)),
            use_3view=True, bench_mode="clutter_shelf", has_occluder=True, lwir_dt_k=5.5,
        ))

    # S5: Diverse Non-Beaker Vessels (Volumetric, Erlenmeyer, Cylinder) + ISO Tolerance -> 35% BODY GRASP (4 scenes)
    erl_m = make_erlenmeyer_flask_mm(); erl_mod = GlassMeshModel(erl_m, "Erlenmeyer_250mL")
    vol_m = make_volumetric_flask_mm(); vol_mod = GlassMeshModel(vol_m, "Volumetric_150mL")
    cyl_m = make_graduated_cylinder_mm(); cyl_mod = GlassMeshModel(cyl_m, "GradCylinder_100mL")
    for i, (m_mm, m_mod) in enumerate([(erl_m, erl_mod), (vol_m, vol_mod), (vol_m, vol_mod), (cyl_m, cyl_mod)]):
        scenes.append(dict(
            regime="S5_Diverse_BodyGrasp", scene_id=f"S5_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=m_mm, nom_model=m_mod, target_kind="grasp",
            elev_deg=float(rng.uniform(23.0, 33.0)), dist_m=float(rng.uniform(0.295, 0.320)),
            use_3view=True, bench_mode="charuco_pad", lwir_dt_k=5.5,
        ))

    # S6: Extreme Cross-Modal Boundary (2x Unheated Zero-dT Ambient Equilibrium 0.35K vs 2x Hot Turbid Foam +15K)
    for i in range(2):
        scenes.append(dict(
            regime="S6a_ZeroDeltaT_Ambient", scene_id=f"S6a_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=float(rng.uniform(22.0, 32.0)), dist_m=0.290,
            use_3view=False, bench_mode="charuco_pad", lwir_dt_k=0.35,  # No heated pad: 0.35 K ambient equilibrium!
        ))
    for i, ff in enumerate([0.86, 0.91]):
        scenes.append(dict(
            regime="S6b_Hot_TurbidFoam", scene_id=f"S6b_{i+1:02d}", idx=len(scenes),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=float(rng.uniform(21.0, 31.0)), dist_m=0.290,
            use_3view=False, bench_mode="low_contrast", foam_fill=ff, lwir_dt_k=15.0,  # Hot 40C turbid reaction!
        ))

    return scenes


def run_physical_limit_sweeps(
    b2_mesh: trimesh.Trimesh,
    b2_model: GlassMeshModel,
    pad: FlankCharucoWorkstationPad,
    stage: WorldMitsubaStage,
) -> tuple[list[dict], list[dict]]:
    """Run two focused ablation sweeps quantifying the 2 real-world effects highlighted to @sthemeow:
      1) Glass-blowing non-axisymmetric rim deformation amplitude (0.0 -> 2.0 mm radial warp)
      2) Uncalibrated close-range lens peripheral aberration scale (0.0 -> 2.8x) & LWIR dT (0.25 -> 10 K)."""
    print("\n=== [Sweep 1] Non-Axisymmetric Glass-Blowing Ovality / Spout Warp Sweep ===")
    rng = np.random.default_rng(20261220)
    sensor = IndustrialSensorSimulator(aberration_scale=1.0)
    asym_rows = []
    for amp in [0.0, 0.35, 0.70, 1.05, 1.45, 1.85]:
        errs_a, errs_b, errs_c2 = [], [], []
        ovals = []
        for rep in range(1):
            cfg = dict(
                regime="SWEEP_ASYM", scene_id=f"ASYM_{amp:.2f}_{rep}", idx=50 + rep,
                nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
                elev_deg=26.0 + 3.0 * rep, dist_m=0.290, use_3view=False,
                bench_mode="charuco_pad", lwir_dt_k=5.5, asym_amp_mm=amp, tol_scale=1.0,
            )
            r = evaluate_single_scene_all_routes(cfg, pad, stage, sensor, rng)
            errs_a.append(r["A_closed_tcp_mm"])
            errs_b.append(r["B_closed_tcp_mm"])
            errs_c2.append(r["C2_hyb_tcp_mm"])
            ovals.append(r["ovality_mm"])
        row = dict(
            asym_amp_mm=amp,
            mean_diameter_ovality_mm=round(float(np.mean(ovals)), 3),
            A_closed_tcp_mm=round(float(np.mean(errs_a)), 3),
            B_polarsens_tcp_mm=round(float(np.mean(errs_b)), 3),
            C2_confocal_tcp_mm=round(float(np.mean(errs_c2)), 3),
        )
        asym_rows.append(row)
        print(f"  amp={amp:.2f}mm (ovality~{row['mean_diameter_ovality_mm']:.2f}mm): A={row['A_closed_tcp_mm']:.3f}mm | B={row['B_polarsens_tcp_mm']:.3f}mm | C2_Confocal={row['C2_confocal_tcp_mm']:.3f}mm")

    with open(os.path.join(OUT_DIR, "sweep_glass_asymmetry.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(asym_rows[0].keys())); w.writeheader(); w.writerows(asym_rows)

    print("\n=== [Sweep 2] Close-Range Uncalibrated Lens Aberration & LWIR Thermal Contrast Sweep ===")
    aberr_rows = []
    for ab_scale, dt_k in [(0.0, 0.25), (0.5, 0.50), (1.0, 1.20), (1.8, 3.00), (2.6, 8.00)]:
        s_ab = IndustrialSensorSimulator(aberration_scale=ab_scale)
        cfg = dict(
            regime="SWEEP_ABERR", scene_id=f"AB_{ab_scale:.1f}", idx=70 + int(ab_scale * 10),
            nom_mesh_mm=b2_mesh, nom_model=b2_model, target_kind="rim",
            elev_deg=26.5, dist_m=0.290, use_3view=False,
            bench_mode="charuco_pad", lwir_dt_k=dt_k, asym_amp_mm=0.35, tol_scale=1.0,
        )
        r = evaluate_single_scene_all_routes(cfg, pad, stage, s_ab, rng)
        row = dict(
            lens_aberration_scale=ab_scale,
            edge_distort_resid_px=round(ab_scale * 0.82, 2),
            A_closed_tcp_mm=r["A_closed_tcp_mm"],
            B_polarsens_tcp_mm=r["B_closed_tcp_mm"],
            lwir_delta_T_kelvin=dt_k,
            C1_lwir_only_tcp_mm=r["C1_lwir_tcp_mm"],
        )
        aberr_rows.append(row)
        print(f"  lens_aberr={ab_scale:.1f}x (~{row['edge_distort_resid_px']:.2f}px) -> A={row['A_closed_tcp_mm']:.3f}mm, B={row['B_polarsens_tcp_mm']:.3f}mm | LWIR dT={dt_k:.2f}K -> C1={row['C1_lwir_only_tcp_mm']:.3f}mm")

    with open(os.path.join(OUT_DIR, "sweep_lens_and_lwir_dt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(aberr_rows[0].keys())); w.writeheader(); w.writerows(aberr_rows)

    return asym_rows, aberr_rows


def generate_figures(rows: list[dict], asym_rows: list[dict], aberr_rows: list[dict]) -> None:
    """Render publication-grade comparison charts for the interactive Raft Artifact."""
    regimes = [
        ("S1_Standard_Drift_Blown", "S1: Standard + Drift\n+ Blown Ovality"),
        ("S2_PaleWall_Water_Meniscus", "S2: Pale Fume Hood\n+ Water Meniscus"),
        ("S3_Shallow_Shelf_5_9deg", "S3: Flat Shelf 5.5-8.8°\n+ Clutter Stripes"),
        ("S4_Occlusion40_Clutter", "S4: 40% Clamp Occl.\n+ Glare Blooming"),
        ("S5_Diverse_BodyGrasp", "S5: Non-Beaker ±3.8%\n(35% Body Grasp)"),
        ("S6a_ZeroDeltaT_Ambient", "S6a: Unheated 0.35K\nThermal Equilibrium"),
        ("S6b_Hot_TurbidFoam", "S6b: Hot Turbid Foam\n+ Pale Background"),
    ]

    routes = [
        ("Route A Open-Loop (No Pad/Servo)", "A_open_tcp_mm", None, "#c95b3c"),
        ("Route A Closed-Loop (5MP RGB · ¥150)", "A_closed_tcp_mm", "A_closed_tr", "#2678b2"),
        ("Route B Polarsens (5MP IMX250MZR · ¥7k)", "B_closed_tcp_mm", "B_closed_tr", "#10856f"),
        ("Route C1 Standalone LWIR (640×512 · ¥20k)", "C1_lwir_tcp_mm", "C1_lwir_tr", "#e09f24"),
        ("Route C2 Hybrid (RGB+LWIR+Confocal · ¥24k)", "C2_hyb_tcp_mm", "C2_hyb_tr", "#6a3d9a"),
    ]

    # Figure 1: Pass Rate (< 1.0 mm & Trusted) Across All 7 Regimes
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=145)
    x = np.arange(len(regimes))
    w = 0.16
    for k, (label, col_e, col_t, color) in enumerate(routes):
        rates = []
        for reg_key, _ in regimes:
            sub = [r for r in rows if r["regime"] == reg_key]
            if not sub:
                rates.append(0.0)
                continue
            ok = sum((r[col_e] < 1.0) and (True if col_t is None else r[col_t] == 1) for r in sub)
            rates.append(100.0 * ok / len(sub))
        ax.bar(x + (k - 2.0) * w, rates, w, label=label, color=color, edgecolor="white", linewidth=0.6)

    ax.set_ylabel("Trusted & True 6-DoF Robot TCP < 1.0 mm (%)", fontsize=10.5)
    ax.set_title("Head-to-Head < 1.0 mm Robotic Guidance Pass Rate Under Full Optical, Sensor & Kinematic Error Chain", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in regimes], fontsize=9.0)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_abc_pass_rates_by_regime.jpg"), bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Empirical Error CDF + Cost-Precision Pareto Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8), dpi=145)
    grid_e = np.linspace(0.0, 4.0, 250)
    for label, col_e, _, color in routes:
        vals = np.array([r[col_e] for r in rows], dtype=np.float64)
        cdf = [100.0 * np.mean(vals <= g) for g in grid_e]
        ls = "--" if "Open-Loop" in label else "-"
        ax1.plot(grid_e, cdf, label=f"{label} (med={np.median(vals):.2f}mm)", color=color, linewidth=2.2, linestyle=ls)
    ax1.axvline(1.0, color="#b02020", linestyle=":", linewidth=1.8, label="1.0 mm Spec Limit")
    ax1.set_xlim(0, 3.8)
    ax1.set_ylim(0, 103)
    ax1.set_xlabel("True Physical 6-DoF Robot Tool Tip 3D Error (mm)", fontsize=10.5)
    ax1.set_ylabel("Cumulative Pass Percentage (%)", fontsize=10.5)
    ax1.set_title("(a) Cumulative End-to-End Robot Precision Distribution (24 Stress Scenes)", fontsize=11.2, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.2)

    costs_k = [0.0, 0.15, 7.0, 20.0, 24.0]
    short_names = ["A Open-Loop\n(¥0)", "Route A\n(¥150)", "Route B\n(¥7k Pol)", "Route C1\n(¥20k LWIR)", "Route C2\n(¥24k Hybrid)"]
    offsets = [(10, 8), (10, 8), (10, 8), (-95, 10), (-100, 10)]
    for idx_r, ((_, col_e, col_t, color), ck, sname) in enumerate(zip(routes, costs_k, short_names)):
        pass_pct = 100.0 * np.mean([(r[col_e] < 1.0) and (True if col_t is None else r[col_t] == 1) for r in rows])
        med_mm = float(np.median([r[col_e] for r in rows]))
        ax2.scatter([ck], [pass_pct], s=190, color=color, zorder=5, edgecolors="#1a252b", linewidths=1.2)
        ax2.annotate(
            f"{sname}\n{pass_pct:.1f}% (<1mm)\nmed {med_mm:.2f}mm",
            xy=(ck, pass_pct),
            xytext=offsets[idx_r],
            textcoords="offset points", fontsize=8.6, fontweight="bold", color=color,
        )
    ax2.set_xlim(-2.0, 28.5)
    ax2.set_ylim(-5, 112)
    ax2.set_xlabel("Incremental Hardware Cost Above Existing Stereo Rig (¥ Thousand RMB)", fontsize=10.5)
    ax2.set_ylabel("All-Regime Trusted & < 1.0 mm Pass Rate (%)", fontsize=10.5)
    ax2.set_title("(b) Cost vs. All-Condition < 1.0 mm Reliability Pareto Frontier", fontsize=11.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "fig_abc_cdf_and_pareto.jpg"), bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Quantitative Physical Limit Sweeps (Blowing Asymmetry & Lens Aberration / LWIR dT)
    if asym_rows and aberr_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.6), dpi=145)
        ov = [r["mean_diameter_ovality_mm"] for r in asym_rows]
        ax1.plot(ov, [r["A_closed_tcp_mm"] for r in asym_rows], "o-", color="#2678b2", lw=2.1, label="Route A (5MP RGB + Nominal CAD)")
        ax1.plot(ov, [r["B_polarsens_tcp_mm"] for r in asym_rows], "s-", color="#10856f", lw=2.1, label="Route B (5MP IMX250MZR + Nominal CAD)")
        ax1.plot(ov, [r["C2_confocal_tcp_mm"] for r in asym_rows], "^-", color="#6a3d9a", lw=2.1, label="Route C2 (+ 4-Arm Confocal Direct Surface Scan)")
        ax1.axhline(1.0, color="#b02020", linestyle=":", lw=1.6, label="1.0 mm Redline")
        ax1.set_xlabel("Glass-Blowing Asymmetric Diameter Ovality 2·a2 (mm)", fontsize=10.2)
        ax1.set_ylabel("End-to-End Robot TCP Error (mm)", fontsize=10.2)
        ax1.set_title("(a) Tolerance to Unmodeled Non-Axisymmetric Glass Deformation", fontsize=11.0, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(fontsize=8.4)

        px_e = [r["edge_distort_resid_px"] for r in aberr_rows]
        ax2.plot(px_e, [r["A_closed_tcp_mm"] for r in aberr_rows], "o-", color="#2678b2", lw=2.1, label="Route A vs Edge Lens Residual (px)")
        ax2.plot(px_e, [r["B_polarsens_tcp_mm"] for r in aberr_rows], "s-", color="#10856f", lw=2.1, label="Route B vs Edge Lens Residual (px)")
        ax2_t = ax2.twiny()
        dts = [r["lwir_delta_T_kelvin"] for r in aberr_rows]
        ax2_t.plot(dts, [r["C1_lwir_only_tcp_mm"] for r in aberr_rows], "d--", color="#e09f24", lw=2.1, label="Route C1 (640×512 LWIR) vs Thermal ΔT (K)")
        ax2_t.set_xlabel("LWIR Scene Thermal Contrast ΔT (Kelvin, top dashed curve)", color="#b37700", fontsize=9.5)
        ax2.axhline(1.0, color="#b02020", linestyle=":", lw=1.6)
        ax2.set_xlabel("Uncalibrated Peripheral Lens Distortion Residual at Tool Marker (px)", fontsize=9.8)
        ax2.set_ylabel("End-to-End Robot TCP Error (mm)", fontsize=10.2)
        ax2.set_title("(b) Close-Range Lens Aberration & LWIR ΔT Sensitivity", fontsize=11.0, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.35)
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_t.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.2)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_abc_physical_limit_sweeps.jpg"), bbox_inches="tight")
        plt.close(fig)

    # Figure 4: 3-Sensor Visual Panel on Zero-Contrast Pale Water-Filled Scene (S2_03)
    p_rgb = os.path.join(OUT_DIR, "vis_S2_03_rgb_L.jpg")
    p_pol = os.path.join(OUT_DIR, "vis_S2_03_pol_dolp_L.jpg")
    p_ir = os.path.join(OUT_DIR, "vis_S2_03_lwir_L.jpg")
    if all(os.path.exists(p) for p in (p_rgb, p_pol, p_ir)):
        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=145)
        axes[0].imshow(cv2.cvtColor(cv2.imread(p_rgb), cv2.COLOR_BGR2RGB))
        axes[0].set_title("(a) Route A: 5MP RGB Bayer + F/3.2 Defocus\n(Pale Wall + 87% Water Meniscus + Tool Collar)", fontsize=10.2, fontweight="bold")
        axes[1].imshow(cv2.cvtColor(cv2.imread(p_pol), cv2.COLOR_BGR2RGB))
        axes[1].set_title("(b) Route B: Sony IMX250MZR Demosaiced DoLP\n(2×2 Wire-Grid Mosaic + Shot Noise; Grazing Rim Lit!)", fontsize=10.2, fontweight="bold")
        axes[2].imshow(cv2.cvtColor(cv2.imread(p_ir), cv2.COLOR_BGR2RGB))
        axes[2].set_title("(c) Route C: 640×512 Boson LWIR 8–14 μm\n(F/1.0 Ge + 50mK NETD; Opaque Glass, Zero Meniscus!)", fontsize=10.2, fontweight="bold")
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fig_abc_s2_sensor_views.jpg"), bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2 scenes only for fast verification")
    ap.add_argument("--shard", type=str, default="all", choices=["all", "s1_s2", "s3_s4", "s5_s6", "sweeps", "merge"])
    args = ap.parse_args()

    t_start = time.time()
    rng_build = np.random.default_rng(20261219)
    cache_dir = os.path.join(ROOT_DIR, "work/render_cache" if args.shard in ("all", "merge") else f"work/render_cache_{args.shard}")
    os.makedirs(cache_dir, exist_ok=True)
    pad = FlankCharucoWorkstationPad(cache_dir)
    stage = WorldMitsubaStage(cache_dir, pad)
    sensor = IndustrialSensorSimulator(aberration_scale=1.0)

    b2_path = os.path.join(ROOT_DIR, "work/downloads/blind40_review/review21/calibration/B2.obj")
    b2_mesh = trimesh.load(b2_path, force="mesh", process=False)
    b2_model = GlassMeshModel.from_obj(b2_path, "B2.obj")

    if args.shard == "sweeps":
        run_physical_limit_sweeps(b2_mesh, b2_model, pad, stage)
        print(f"\n=== SHARD [sweeps] COMPLETE in {time.time()-t_start:.1f}s ===")
        return

    if args.shard == "merge":
        rows = []
        for s_name in ("s1_s2", "s3_s4", "s5_s6"):
            p_s = os.path.join(OUT_DIR, f"shard_{s_name}.csv")
            with open(p_s, "r") as f:
                for r in csv.DictReader(f):
                    # Cast numeric columns back from CSV strings
                    parsed = {}
                    for k_c, v_c in r.items():
                        if k_c in ("regime", "scene_id", "vessel", "target_kind"):
                            parsed[k_c] = v_c
                        elif k_c.endswith("_tr") or k_c.endswith("_ok") or k_c.endswith("_hits"):
                            parsed[k_c] = int(float(v_c))
                        else:
                            parsed[k_c] = float(v_c)
                    rows.append(parsed)
        csv_path = os.path.join(OUT_DIR, "routes_abc_24scenes.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)

        asym_rows = []
        p_as = os.path.join(OUT_DIR, "sweep_glass_asymmetry.csv")
        if os.path.exists(p_as):
            with open(p_as) as f:
                asym_rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        aberr_rows = []
        p_ab = os.path.join(OUT_DIR, "sweep_lens_and_lwir_dt.csv")
        if os.path.exists(p_ab):
            with open(p_ab) as f:
                aberr_rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]

        generate_figures(rows, asym_rows, aberr_rows)
    else:
        all_scenes = build_30_benchmark_scenes(b2_mesh, b2_model, rng_build)
        if args.smoke:
            scenes = [all_scenes[0], all_scenes[5]]
        elif args.shard == "s1_s2":
            scenes = [s for s in all_scenes if s["regime"].startswith(("S1_", "S2_"))]
        elif args.shard == "s3_s4":
            scenes = [s for s in all_scenes if s["regime"].startswith(("S3_", "S4_"))]
        elif args.shard == "s5_s6":
            scenes = [s for s in all_scenes if s["regime"].startswith(("S5_", "S6a_", "S6b_"))]
        else:
            scenes = all_scenes

        rows = []
        for k, sc in enumerate(scenes):
            ts = time.time()
            scene_rng = np.random.default_rng(20261219 + sc["idx"] * 1009)
            vis_tag = f"vis_{sc['scene_id']}" if sc["scene_id"] in ("S1_01", "S2_03", "S3_02", "S6b_01") else None
            row = evaluate_single_scene_all_routes(sc, pad, stage, sensor, scene_rng, save_vis_prefix=vis_tag)
            rows.append(row)
            print(
                f"[{args.shard} {k+1:02d}/{len(scenes):02d} {row['scene_id']:7s} {row['regime']:26s}] "
                f"A_open={row['A_open_tcp_mm']:.2f}mm | "
                f"A={row['A_closed_tcp_mm']:.3f}mm(tr={row['A_closed_tr']}) | "
                f"B_Pol={row['B_closed_tcp_mm']:.3f}mm(tr={row['B_closed_tr']}) | "
                f"C1_LWIR={row['C1_lwir_tcp_mm']:.3f}mm(tr={row['C1_lwir_tr']}) | "
                f"C2_Hyb={row['C2_hyb_tcp_mm']:.3f}mm(conf={row['C2_confocal_ok']}) "
                f"[{time.time()-ts:.1f}s]",
                flush=True,
            )

        out_csv_name = f"shard_{args.shard}.csv" if args.shard != "all" else "routes_abc_24scenes.csv"
        with open(os.path.join(OUT_DIR, out_csv_name), "w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)

        if args.shard != "all":
            print(f"\n=== SHARD [{args.shard}] SAVED {len(rows)} SCENES TO {out_csv_name} in {time.time()-t_start:.1f}s ===")
            return

        asym_rows, aberr_rows = ([], [])
        if not args.smoke:
            asym_rows, aberr_rows = run_physical_limit_sweeps(b2_mesh, b2_model, pad, stage)
            generate_figures(rows, asym_rows, aberr_rows)

    # Summarize overall & per-regime metrics
    def stats_for(sub_rows: list[dict], col_e: str, col_t: str | None) -> dict:
        errs = [r[col_e] for r in sub_rows]
        tr_pass = sum((r[col_e] < 1.0) and (True if col_t is None else r[col_t] == 1) for r in sub_rows)
        false_acc = sum((r[col_e] >= 1.0) and (False if col_t is None else r[col_t] == 1) for r in sub_rows)
        tr_errs = [r[col_e] for r in sub_rows if (True if col_t is None else r[col_t] == 1)]
        return dict(
            n=len(sub_rows),
            trusted_pass_1mm=tr_pass,
            pass_rate_pct=round(100.0 * tr_pass / max(len(sub_rows), 1), 1),
            false_accepts=false_acc,
            all_median_mm=round(float(np.median(errs)), 3),
            all_p90_mm=round(float(np.percentile(errs, 90)), 3),
            all_max_mm=round(float(np.max(errs)), 3),
            trusted_median_mm=round(float(np.median(tr_errs)), 3) if tr_errs else None,
            trusted_max_mm=round(float(np.max(tr_errs)), 3) if tr_errs else None,
        )

    route_defs = {
        "Route_A_OpenLoop": ("A_open_tcp_mm", None),
        "Route_A_ClosedLoop_5MP_RGB": ("A_closed_tcp_mm", "A_closed_tr"),
        "Route_B_Polarsens_IMX250MZR": ("B_closed_tcp_mm", "B_closed_tr"),
        "Route_C1_Standalone_LWIR_640x512": ("C1_lwir_tcp_mm", "C1_lwir_tr"),
        "Route_C2_Hybrid_RGB_LWIR_Confocal": ("C2_hyb_tcp_mm", "C2_hyb_tr"),
    }

    summary = {
        "total_scenes": len(rows),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "overall": {rk: stats_for(rows, ce, ct) for rk, (ce, ct) in route_defs.items()},
        "by_regime": {},
        "sweep_glass_asymmetry": asym_rows,
        "sweep_lens_and_lwir_dt": aberr_rows,
    }
    for reg in sorted(set(r["regime"] for r in rows)):
        sub = [r for r in rows if r["regime"] == reg]
        summary["by_regime"][reg] = {rk: stats_for(sub, ce, ct) for rk, (ce, ct) in route_defs.items()}

    with open(os.path.join(OUT_DIR, "routes_abc_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== ROUTES A / B / C BENCHMARK COMPLETE ===")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
