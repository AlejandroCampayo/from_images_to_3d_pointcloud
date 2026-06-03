"""
BundleAdjustment.py
====================
Global (or local) Bundle Adjustment for incremental SfM.

Jointly optimises ALL camera poses and ALL 3-D points to minimise the
total reprojection error across every saved correspondence pair.

Conventions
-----------
* Camera pose: rotation R (3x3), camera centre C (world coords).
  Projection:  x = K [R | -RC] X
* Rodrigues angle-axis vector rvec (3-D) is used during optimisation so
  that R stays on SO(3) without constraints.
* Camera 0 is kept fixed to remove the 7-DoF gauge freedom.
"""

import os
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def _rodrigues_to_R(rvec: np.ndarray) -> np.ndarray:
    """Convert a Rodrigues angle-axis vector to a 3x3 rotation matrix."""
    theta = float(np.linalg.norm(rvec))
    if theta < 1e-12:
        return np.eye(3)
    k = rvec / theta
    K_x = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K_x + (1.0 - np.cos(theta)) * (K_x @ K_x)


def _R_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a Rodrigues angle-axis vector."""
    tr = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = float(np.arccos(tr))
    if theta < 1e-12:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    return theta * axis


class BundleAdjustment:
    """Joint Bundle Adjustment over cameras and pairwise 3-D point clouds."""

    def __init__(self, ba_loss='huber', ba_f_scale_mult=3.0, ba_f_scale_min=5.0, ba_f_scale_max=200.0):
        self.ba_loss = ba_loss
        self.ba_f_scale_mult = ba_f_scale_mult
        self.ba_f_scale_min = ba_f_scale_min
        self.ba_f_scale_max = ba_f_scale_max

    def _build_problem(self, R_set, C_set, corr_dir, points_dir, cam_indices):
        fixed_cam = cam_indices[0]
        free_cams = cam_indices[1:]
        free_to_local = {g: l for l, g in enumerate(free_cams)}
        all_to_local = {g: l for l, g in enumerate(cam_indices)}
        n_free_cams = len(free_cams)

        cam0_params = np.concatenate([_R_to_rodrigues(R_set[fixed_cam]), np.asarray(C_set[fixed_cam]).ravel()])

        free_cam_params = []
        for g in free_cams:
            free_cam_params.append(np.concatenate([_R_to_rodrigues(R_set[g]), np.asarray(C_set[g]).ravel()]))
        free_cam_flat = np.concatenate(free_cam_params) if free_cam_params else np.empty(0)

        pairs = []
        pts_flat_list = []
        pt_offset = 0

        cam_set = set(cam_indices)
        for fname in sorted(os.listdir(points_dir)):
            if not fname.endswith('.txt'):
                continue
            parts = fname.replace('.txt', '').split('_')
            if len(parts) != 2:
                continue
            try:
                gi, gj = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if gi not in cam_set or gj not in cam_set:
                continue

            fc_path = os.path.join(corr_dir, fname)
            pt_path = os.path.join(points_dir, fname)
            if not os.path.exists(fc_path) or not os.path.exists(pt_path):
                continue
            try:
                fc = np.loadtxt(fc_path)
                pts3 = np.loadtxt(pt_path)
            except Exception:
                continue
            if fc.ndim == 1:
                fc = fc.reshape(1, -1)
            if pts3.ndim == 1:
                pts3 = pts3.reshape(1, -1)

            n_pts = min(fc.shape[0], pts3.shape[0])
            if n_pts == 0 or fc.shape[1] < 4 or pts3.shape[1] < 3:
                continue
            fc, pts3 = fc[:n_pts], pts3[:n_pts]

            finite_mask = np.all(np.isfinite(pts3), axis=1)
            if not np.any(finite_mask):
                continue
            fc = fc[finite_mask]
            pts3 = pts3[finite_mask]
            n_pts = pts3.shape[0]

            pairs.append(dict(
                fname=fname,
                li_free=free_to_local.get(gi, -1),
                lj_free=free_to_local.get(gj, -1),
                li_all=all_to_local[gi],
                lj_all=all_to_local[gj],
                pt_start=pt_offset,
                n_pts=n_pts,
                uv1=fc[:, 0:2].copy(),
                uv2=fc[:, 2:4].copy(),
            ))
            pts_flat_list.append(pts3[:, :3].ravel())
            pt_offset += n_pts

        n_pts_total = pt_offset
        pts_flat = np.concatenate(pts_flat_list) if pts_flat_list else np.empty(0)
        params0 = np.concatenate([free_cam_flat, pts_flat])
        return params0, cam0_params, pairs, n_free_cams, n_pts_total

    def _sparsity(self, pairs, n_free_cams, n_pts_total):
        n_cam_params = n_free_cams * 6
        n_params = n_cam_params + n_pts_total * 3
        n_residuals = sum(p['n_pts'] * 4 for p in pairs)

        A = lil_matrix((n_residuals, n_params), dtype=np.int8)
        r = 0
        for p in pairs:
            li_free = p['li_free']
            lj_free = p['lj_free']
            pt_base = n_cam_params + p['pt_start'] * 3
            for k in range(p['n_pts']):
                pk = pt_base + k * 3
                if li_free >= 0:
                    cs = li_free * 6
                    A[r, cs:cs + 6] = 1
                    A[r + 1, cs:cs + 6] = 1
                if lj_free >= 0:
                    cs = lj_free * 6
                    A[r + 2, cs:cs + 6] = 1
                    A[r + 3, cs:cs + 6] = 1
                A[r:r + 4, pk:pk + 3] = 1
                r += 4
        return A

    def _residuals(self, params_free, cam0_params, pairs, n_free_cams, K):
        n_cam_params = n_free_cams * 6
        cam_arr = params_free[:n_cam_params].reshape(n_free_cams, 6) if n_free_cams > 0 else np.empty((0, 6))
        pts_all = params_free[n_cam_params:]

        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        cam_Rt = {}
        R0 = _rodrigues_to_R(cam0_params[:3])
        cam_Rt[0] = (R0, -R0 @ cam0_params[3:])

        def get_Rt(li_free, li_all):
            if li_all not in cam_Rt:
                cp = cam_arr[li_free]
                Rc = _rodrigues_to_R(cp[:3])
                cam_Rt[li_all] = (Rc, -Rc @ cp[3:])
            return cam_Rt[li_all]

        res_list = []
        for p in pairs:
            R_i, t_i = get_Rt(p['li_free'], p['li_all'])
            R_j, t_j = get_Rt(p['lj_free'], p['lj_all'])
            uv1 = p['uv1']
            uv2 = p['uv2']
            pts = pts_all[p['pt_start'] * 3:(p['pt_start'] + p['n_pts']) * 3].reshape(-1, 3)

            pi = (R_i @ pts.T).T + t_i
            zi = pi[:, 2]
            valid_i = np.abs(zi) > 1e-8
            denom_i = np.where(valid_i, zi, 1.0)
            u_i = np.where(valid_i, fx * pi[:, 0] / denom_i + cx, uv1[:, 0])
            v_i = np.where(valid_i, fy * pi[:, 1] / denom_i + cy, uv1[:, 1])

            pj = (R_j @ pts.T).T + t_j
            zj = pj[:, 2]
            valid_j = np.abs(zj) > 1e-8
            denom_j = np.where(valid_j, zj, 1.0)
            u_j = np.where(valid_j, fx * pj[:, 0] / denom_j + cx, uv2[:, 0])
            v_j = np.where(valid_j, fy * pj[:, 1] / denom_j + cy, uv2[:, 1])

            r = np.column_stack([uv1[:, 0] - u_i, uv1[:, 1] - v_i, uv2[:, 0] - u_j, uv2[:, 1] - v_j])
            res_list.append(r.ravel())

        return np.concatenate(res_list) if res_list else np.empty(0)

    def run(self, R_set, C_set, K, corr_dir, points_dir, cam_indices=None, max_iter=100, verbose=True, loss_override=None):
        if cam_indices is None:
            cam_indices = list(range(len(R_set)))
        if len(cam_indices) < 2:
            if verbose:
                print('  [BA] Need >= 2 cameras, skipping.')
            return R_set, C_set

        params0, cam0_params, pairs, n_free_cams, n_pts_total = self._build_problem(
            R_set, C_set, corr_dir, points_dir, cam_indices
        )

        if len(pairs) == 0 or n_pts_total == 0:
            if verbose:
                print('  [BA] No valid pairs loaded, skipping.')
            return R_set, C_set

        if verbose:
            n_residuals = sum(p['n_pts'] * 4 for p in pairs)
            print(f'  [BA] cameras={len(cam_indices)} free={n_free_cams} points={n_pts_total} pairs={len(pairs)} residuals={n_residuals}')

        r0 = self._residuals(params0, cam0_params, pairs, n_free_cams, K)
        rms_before = float(np.sqrt(np.mean(r0 ** 2)))
        if verbose:
            print(f'  [BA] RMS reprojection before: {rms_before:.2f} px')

        A = self._sparsity(pairs, n_free_cams, n_pts_total)

        def residual_fn(params):
            return self._residuals(params, cam0_params, pairs, n_free_cams, K)

        f_scale_val = float(np.clip(rms_before * self.ba_f_scale_mult, self.ba_f_scale_min, self.ba_f_scale_max))
        active_loss = loss_override if loss_override is not None else self.ba_loss

        result = least_squares(
            residual_fn,
            params0,
            jac_sparsity=A,
            method='trf',
            max_nfev=max_iter,
            verbose=1 if verbose else 0,
            loss=active_loss,
            f_scale=f_scale_val,
            xtol=1e-12,
            ftol=1e-8,
            gtol=1e-8,
        )

        optimized = result.x
        r1 = self._residuals(optimized, cam0_params, pairs, n_free_cams, K)
        rms_after = float(np.sqrt(np.mean(r1 ** 2)))
        if verbose:
            print(f'  [BA] RMS reprojection after:  {rms_after:.2f} px')

        free_cams = cam_indices[1:]
        cam_arr = optimized[:n_free_cams * 6].reshape(n_free_cams, 6) if n_free_cams > 0 else np.empty((0, 6))
        for local_i, global_i in enumerate(free_cams):
            R_set[global_i] = _rodrigues_to_R(cam_arr[local_i, :3])
            C_set[global_i] = cam_arr[local_i, 3:]

        pts_all_opt = optimized[n_free_cams * 6:]
        for p in pairs:
            pts_opt = pts_all_opt[p['pt_start'] * 3:(p['pt_start'] + p['n_pts']) * 3].reshape(-1, 3)
            np.savetxt(os.path.join(points_dir, p['fname']), pts_opt)

        return R_set, C_set


BundleAdjustment.optimize_3D_X_R_C = lambda self, *a, **kw: (
    print('  [BA] optimize_3D_X_R_C is deprecated, use run() instead.')
)

__all__ = ['BundleAdjustment']
