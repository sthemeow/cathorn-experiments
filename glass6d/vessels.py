"""Glassware CAD & Full-3D Non-Axisymmetric Grazing Contour Engine (Dahua-Glass6D).

Supports:
1. Arbitrary real 3D CAD meshes (e.g. LabUtopia B1.obj, B2.obj WITH pouring spout preserved,
   not stripped to an axisymmetric meridian!).
2. Physically accurate double-walled hollow borosilicate glassware meshes (outer wall, inner wall,
   rounded toroidal lip, thick flat/filleted bottom) for diverse lab vessel families:
   - Erlenmeyer Conical Flask (narrow neck + tapered conical body)
   - Volumetric Flask (ultra-narrow 17mm neck + wide lower bulb, tall 165mm lever arm)
   - Graduated Cylinder (tall slender cylinder + wide stabilizing foot)
3. Optional liquid volume mesh (curved concave meniscus + water body, n=1.333) inside any vessel.
4. Fast vectorized 3D triangle-mesh grazing contour extraction: exact zero-crossings of
   n(P) . (P - C_cam) = 0 across mesh edges, enabling true 6-DoF fitting including yaw (spout).
"""
from __future__ import annotations
import numpy as np
import trimesh


class GlassMeshModel:
    """Full 3D CAD model of a glass vessel (with non-axisymmetric features like spouts preserved),
    plus meridian profile summary for fast coarse initialization and side-wall bisectors."""

    def __init__(self, mesh_mm: trimesh.Trimesh, name: str = "vessel"):
        self.name = name
        # Mesh is stored in metres, local frame: +Z up, origin at (axis, highest rim plane)
        # matching LabUtopia B1/B2 convention, AND we record bottom z_min < 0.
        V = np.asarray(mesh_mm.vertices, dtype=np.float64) * 1e-3
        F = np.asarray(mesh_mm.faces, dtype=np.int64)
        self.z_top = float(V[:, 2].max())
        self.z_bot = float(V[:, 2].min())
        self.H = self.z_top - self.z_bot
        # Shift so z=0 is at the bottom on the symmetry axis, and record origin_h = -z_bot_orig
        # so rim scoring point in original mesh coordinates (0,0,0) is base + axis * origin_h * sh
        self.origin_h = float(-self.z_bot)
        V_shifted = V.copy()
        V_shifted[:, 2] -= self.z_bot

        self.mesh = trimesh.Trimesh(vertices=V_shifted, faces=F, process=True)
        self.V = np.asarray(self.mesh.vertices, dtype=np.float64)
        self.F = np.asarray(self.mesh.faces, dtype=np.int64)
        self.VN = np.asarray(self.mesh.vertex_normals, dtype=np.float64)

        # Unique undirected edges for vectorized grazing contour zero-crossing
        edges = np.sort(
            np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]),
            axis=1,
        )
        self.edges = np.unique(edges, axis=0)

        # Precompute relative height hrel in [0, 1] and outwardness filter
        # (exclude inner-wall vertices where radial normal points inward toward axis, except near top lip)
        r_xy = np.hypot(self.V[:, 0], self.V[:, 1]) + 1e-12
        radial_dot = (self.V[:, 0] * self.VN[:, 0] + self.V[:, 1] * self.VN[:, 1]) / r_xy
        self.is_outer_or_lip = (radial_dot > -0.15) | (self.V[:, 2] > self.H - 4.5e-3)

        e0, e1 = self.edges[:, 0], self.edges[:, 1]
        keep_e = self.is_outer_or_lip[e0] & self.is_outer_or_lip[e1] & (
            (self.V[e0, 2] > 1.5e-3) | (self.V[e1, 2] > 1.5e-3)
        )
        self.outer_edges = self.edges[keep_e]

        # Extract spout azimuth (if any) and EXACT axisymmetric outer+lip profile from mesh meridian
        top_mask = self.V[:, 2] > self.H - 0.03 * self.H
        r_top = np.hypot(self.V[top_mask, 0], self.V[top_mask, 1])
        th_top = np.arctan2(self.V[top_mask, 1], self.V[top_mask, 0])
        self.spout_az_rad = float(th_top[np.argmax(r_top)])
        self.has_spout = bool((r_top.max() - np.median(r_top)) > 0.8e-3)

        # Exact meridian walk opposite the spout (preserving exact sub-micron lip curvature!)
        mer_p = self._extract_exact_meridian()
        if mer_p is not None and len(mer_p) >= 8:
            self.meridian_rz = mer_p
            # Monotone-z summary for body interpolation (liquid meniscus / coarse silhouette)
            up_idx = int(np.argmax(mer_p[:, 1]))
            self.z_prof = mer_p[: up_idx + 1, 1]
            self.r_prof = mer_p[: up_idx + 1, 0]
        else:
            ang_diff = np.abs(np.angle(np.exp(1j * (np.arctan2(self.V[:, 1], self.V[:, 0]) - self.spout_az_rad))))
            non_spout = (ang_diff > np.radians(40.0)) & (radial_dot > 0.2)
            z_bins = np.linspace(2e-3, self.H, 160)
            r_prof, z_prof = [], []
            for k in range(len(z_bins) - 1):
                sel = non_spout & (self.V[:, 2] >= z_bins[k]) & (self.V[:, 2] < z_bins[k + 1])
                if sel.any():
                    r_prof.append(float(np.percentile(np.hypot(self.V[sel, 0], self.V[sel, 1]), 95)))
                    z_prof.append(0.5 * (z_bins[k] + z_bins[k + 1]))
            self.z_prof = np.array(z_prof, dtype=np.float64)
            self.r_prof = np.array(r_prof, dtype=np.float64)
            self.meridian_rz = np.c_[self.r_prof, self.z_prof]

        self.R_lip = float(self.r_prof[-1]) if len(self.r_prof) else float(np.median(r_top))
        self.R_body = float(np.percentile(self.r_prof, 85)) if len(self.r_prof) else self.R_lip

    def _extract_exact_meridian(self, tol_deg: float = 0.8) -> np.ndarray | None:
        """Walk exact mesh edges along the meridian 180 deg opposite the spout from bottom,
        up the outer wall, over the rounded lip top, to the inner lip equator."""
        r = np.hypot(self.V[:, 0], self.V[:, 1])
        th = np.degrees(np.arctan2(self.V[:, 1], self.V[:, 0]))
        spout_deg = np.degrees(self.spout_az_rad)
        want = (spout_deg + 180.0 + 180.0) % 360.0 - 180.0
        off = r > 1e-6 * r.max()
        diff = np.abs((th - want + 180.0) % 360.0 - 180.0)
        best = float(th[off][np.argmin(diff[off])])
        on = (np.abs((th - best + 180.0) % 360.0 - 180.0) < tol_deg) | (~off)
        idx = np.nonzero(on)[0]
        if len(idx) < 10:
            return None
        pos = {int(i): True for i in idx}
        nb: dict[int, set[int]] = {int(i): set() for i in idx}
        for f in self.F:
            for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                ia, ib = int(a), int(b)
                if ia in pos and ib in pos:
                    nb[ia].add(ib)
                    nb[ib].add(ia)
        axis_pts = [int(i) for i in idx if not off[i]]
        start = min(axis_pts, key=lambda i: self.V[i, 2]) if axis_pts else int(idx[np.argmin(self.V[idx, 2])])
        path, prev = [start], None
        while True:
            nxt = [j for j in nb[path[-1]] if j != prev and j not in path]
            if not nxt:
                break
            nxt.sort(key=lambda j: (not off[j], np.hypot(r[j] - r[path[-1]], self.V[j, 2] - self.V[path[-1], 2])))
            prev = path[-1]
            path.append(nxt[0])
        P = np.c_[r[path], self.V[path, 2]]
        H = float(P[:, 1].max())
        top = int(np.argmax(P[:, 1]))
        if top < 4:
            return None
        up = np.arange(top + 1)
        near_top = up[P[up, 1] > H - 3.5e-3]
        eq = near_top[np.argmax(P[near_top, 0])] if len(near_top) else top
        end = top
        while end + 1 < len(P) and P[end + 1, 1] >= P[eq, 1] - 1e-9:
            end += 1
        first = int(np.argmax(P[:, 0] > 0.35 * P[:, 0].max()))
        return P[max(first - 1, 0) : end + 1]

    @classmethod
    def from_obj(cls, path: str, name: str | None = None) -> "GlassMeshModel":
        m = trimesh.load(path, force="mesh", process=False)
        return cls(m, name=name or path.split("/")[-1])

    def grazing_contour_3d(
        self,
        cam_in_vessel: np.ndarray,
        sr: float = 1.0,
        sh: float = 1.0,
        z_rel_range: tuple[float, float] = (0.02, 1.01),
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact 3D grazing contour points P (in scaled vessel frame), outward normals N,
        and relative height hrel in [0, 1], including non-axisymmetric spout geometry."""
        V = self.V * np.array([sr, sr, sh])
        VN = self.VN / np.array([sr, sr, sh])
        VN /= np.linalg.norm(VN, axis=1, keepdims=True) + 1e-12

        # Grazing condition: VN . (V - C) = 0
        f = np.einsum("ij,ij->i", VN, V - cam_in_vessel[None, :])
        e0, e1 = self.outer_edges[:, 0], self.outer_edges[:, 1]
        f0, f1 = f[e0], f[e1]
        cross = (f0 * f1) < 0.0
        i0, i1 = e0[cross], e1[cross]
        a = (f[i0] / (f[i0] - f[i1] + 1e-30))[:, None]

        P = (1.0 - a) * V[i0] + a * V[i1]
        hrel = P[:, 2] / (self.H * sh)
        keep = (hrel >= z_rel_range[0]) & (hrel <= z_rel_range[1])
        P, hrel = P[keep], hrel[keep]
        N = (1.0 - a[keep]) * VN[i0[keep]] + a[keep] * VN[i1[keep]]
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        return P, N, hrel


def revolve_hollow_vessel_mm(
    outer_rz_mm: np.ndarray,
    wall_mm: float = 1.8,
    bottom_mm: float = 3.2,
    spout_mm: float = 0.0,
    n_az: int = 96,
) -> trimesh.Trimesh:
    """Create a watertight hollow double-walled glass vessel mesh in mm, with origin at
    (axis, highest rim plane) and optional -X pouring spout, matching LabUtopia convention."""
    # outer_rz_mm: (M, 2) from bottom outer radius up to just below lip top
    r_out = outer_rz_mm[:, 0]
    z_out = outer_rz_mm[:, 1]
    H = float(z_out[-1])
    R_top = float(r_out[-1])
    lip_r = 0.5 * wall_mm

    # Build closed cross-section in (r, z):
    # 1. Bottom center (0, 0) -> bottom corner (r_out[0], 0)
    # 2. Outer wall up to H - lip_r
    # 3. Semicircular rounded toroidal lip over top (center at R_top - lip_r, H - lip_r)
    # 4. Inner wall down to bottom_mm -> inner bottom center (0, bottom_mm)
    phis = np.linspace(0.0, np.pi, 13)
    lip_rc = R_top - lip_r
    lip_zc = H - lip_r
    lip_pts = np.c_[lip_rc + lip_r * np.cos(phis), lip_zc + lip_r * np.sin(phis)]

    inner_rz = np.c_[np.maximum(r_out[::-1] - wall_mm, 1.5), np.maximum(z_out[::-1] - lip_r, bottom_mm)]
    mask_in = inner_rz[:, 1] > bottom_mm + 0.5
    inner_rz = inner_rz[mask_in]

    prof = np.vstack([
        [[0.0, 0.0]],
        outer_rz_mm[:-1],
        lip_pts,
        inner_rz,
        [[0.0, bottom_mm]],
    ])
    # Shift Z so highest lip point is z = 0 (LabUtopia convention: origin at top rim center!)
    z_max = float(prof[:, 1].max())
    prof[:, 1] -= z_max

    thetas = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    M = len(prof)
    verts = []
    for th in thetas:
        # Optional pouring spout near theta = pi (-X direction) near the top 10 mm
        spout_w = np.exp(-0.5 * (np.angle(np.exp(1j * (th - np.pi))) / np.radians(14.0)) ** 2)
        for r_i, z_i in prof:
            top_w = np.clip((z_i + 12.0) / 12.0, 0.0, 1.0) if r_i > 1e-3 else 0.0
            rr = r_i + spout_mm * spout_w * (top_w ** 2)
            verts.append([rr * np.cos(th), rr * np.sin(th), z_i])
    verts = np.array(verts, dtype=np.float64)

    faces = []
    for k in range(n_az):
        kn = (k + 1) % n_az
        for i in range(M - 1):
            v00 = k * M + i
            v01 = k * M + i + 1
            v10 = kn * M + i
            v11 = kn * M + i + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def make_erlenmeyer_flask_mm(
    R_base: float = 44.0,
    R_neck: float = 17.5,
    H_total: float = 125.0,
    wall_mm: float = 1.8,
) -> trimesh.Trimesh:
    """Standard 250 mL Erlenmeyer conical flask in mm."""
    z1 = np.linspace(0.0, 12.0, 8)
    r1 = R_base - 4.0 * np.cos(np.linspace(0, np.pi / 2, 8))
    z2 = np.linspace(13.0, 92.0, 35)
    r2 = np.interp(z2, [13.0, 92.0], [R_base, R_neck])
    z3 = np.linspace(93.0, H_total - 4.0, 12)
    r3 = np.full_like(z3, R_neck)
    z4 = np.linspace(H_total - 3.5, H_total, 6)
    r4 = R_neck + 1.6 * np.sin(np.linspace(0, np.pi / 2, 6))
    rz = np.c_[np.concatenate([r1, r2, r3, r4]), np.concatenate([z1, z2, z3, z4])]
    return revolve_hollow_vessel_mm(rz, wall_mm=wall_mm, spout_mm=0.0)


def make_volumetric_flask_mm(
    R_bulb: float = 36.0,
    R_neck: float = 8.5,
    H_total: float = 155.0,
    wall_mm: float = 1.6,
) -> trimesh.Trimesh:
    """Standard 100/200 mL narrow-neck volumetric flask in mm (severe lever-arm test!)."""
    z = np.linspace(0.0, H_total, 80)
    r = np.empty_like(z)
    for i, zi in enumerate(z):
        if zi < 55.0:
            # Pear-shaped lower bulb with flat base R=24 mm expanding to R_bulb at z=32 mm
            u = (zi - 30.0) / 28.0
            r[i] = 22.0 + (R_bulb - 22.0) * np.clip(1.0 - u ** 2, 0.0, 1.0)
        elif zi < 80.0:
            t = (zi - 55.0) / 25.0
            s = 0.5 - 0.5 * np.cos(np.pi * t)
            r[i] = (1 - s) * (22.0 + (R_bulb - 22.0) * (1.0 - ((55.0 - 30.0) / 28.0) ** 2)) + s * R_neck
        elif zi < H_total - 4.0:
            r[i] = R_neck
        else:
            t = (zi - (H_total - 4.0)) / 4.0
            r[i] = R_neck + 1.4 * np.sin(0.5 * np.pi * t)
    return revolve_hollow_vessel_mm(np.c_[r, z], wall_mm=wall_mm, spout_mm=0.0)


def make_graduated_cylinder_mm(
    R_tube: float = 16.5,
    H_total: float = 145.0,
    wall_mm: float = 1.7,
) -> trimesh.Trimesh:
    """Graduated cylinder with wide foot and top pouring spout."""
    z1 = np.linspace(0.0, 6.0, 6)
    r1 = np.full_like(z1, R_tube * 1.65)
    z2 = np.linspace(6.5, 11.0, 5)
    r2 = np.interp(z2, [6.5, 11.0], [R_tube * 1.65, R_tube])
    z3 = np.linspace(12.0, H_total, 45)
    r3 = np.full_like(z3, R_tube)
    rz = np.c_[np.concatenate([r1, r2, r3]), np.concatenate([z1, z2, z3])]
    return revolve_hollow_vessel_mm(rz, wall_mm=wall_mm, spout_mm=2.4)


def make_liquid_meniscus_mesh_mm(
    vessel: GlassMeshModel,
    fill_fraction: float = 0.82,
    meniscus_rise_mm: float = 1.6,
    wall_clearance_mm: float = 1.75,
    n_az: int = 72,
) -> trimesh.Trimesh:
    """Create a clear liquid volume mesh (with physically curved concave capillary meniscus)
    inside `vessel`, in original vessel mm coordinates (z=0 at highest rim plane)."""
    H_mm = vessel.H * 1e3
    z_bot_mm = -vessel.origin_h * 1e3 + 3.4
    z_top_mm = -vessel.origin_h * 1e3 + fill_fraction * H_mm

    zs = np.linspace(z_bot_mm, z_top_mm, 32)
    z_rel_m = (zs * 1e-3 + vessel.origin_h)
    r_outer_mm = np.interp(z_rel_m, vessel.z_prof, vessel.r_prof) * 1e3
    r_liq = np.maximum(r_outer_mm - wall_clearance_mm, 2.0)

    # Concave capillary meniscus on top surface: z(r) = z_top + meniscus_rise * (r / R)^4 - meniscus_rise
    R_surf = r_liq[-1]
    s_rad = np.linspace(1.0, 0.0, 12)
    top_r = R_surf * s_rad
    top_z = z_top_mm - meniscus_rise_mm * (1.0 - s_rad ** 4)

    prof = np.vstack([
        [[0.0, z_bot_mm]],
        np.c_[r_liq, zs],
        np.c_[top_r[1:], top_z[1:]],
    ])
    thetas = np.linspace(0.0, 2.0 * np.pi, n_az, endpoint=False)
    M = len(prof)
    verts = np.array([[r * np.cos(th), r * np.sin(th), z] for th in thetas for r, z in prof], dtype=np.float64)
    faces = []
    for k in range(n_az):
        kn = (k + 1) % n_az
        for i in range(M - 1):
            v00, v01 = k * M + i, k * M + i + 1
            v10, v11 = kn * M + i, kn * M + i + 1
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces), process=True)
    trimesh.repair.fix_normals(m)
    return m
