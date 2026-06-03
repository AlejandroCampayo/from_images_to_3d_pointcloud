"""Incremental Structure-from-Motion.

Starts from a two-view essential-matrix bootstrap, then registers each remaining
camera with PnP and triangulates new points, interleaving local bundle
adjustment and a final global pass. The box is rotationally symmetric, which
makes naive incremental SfM flip cameras and drift, so the engine adds a few
guards:

  - skip_cams: drop cameras that lock onto the wrong (mirror) side of the box
  - a continuity check that rejects PnP poses jumping too far from the previous
    camera, with an essential-matrix fallback from the nearest registered view
  - bundle-adjustment guards that revert large rotation flips and rescale a
    collapsed baseline
  - re-triangulation and cache cleanup after each bundle-adjustment step

Correspondences are read from a directory of `<i>_<j>.txt` files (camera indices
i < j, one match per line as `x1 y1 x2 y2`). Results are written as
`3D_points/`, `filterted_correspondences/`, and `poses.npz` (R_set, C_set,
skip_cams).
"""
import os, json, time
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import KDTree

from core.bundle_adjustment import BundleAdjustment
from core.fundamental_matrix import FundamentalMatrix
from core.point_filter import PointFilter
from core.pnp_ransac import PnpRansac
from core.triangulation import Triangulation
from core.utils import get_projection_matrix, load_correspondences


DEFAULTS = dict(
    bootstrap_cam     = 1,
    max_images        = 25,
    skip_cams         = [2],
    random_seed       = 7,
    ransac_iters_f    = 2000,
    ransac_thresh_f   = 0.002,
    pnp_iters         = 200,
    pnp_thresh_px     = 15.0,
    match_radius_px   = 10.0,
    ba_interval       = 5,
    ba_local_window   = 8,
    ba_loss           = 'huber',
    ba_loss_bootstrap = None,
    ba_f_scale_mult   = 3.0,
    ba_f_scale_min    = 5.0,
    ba_f_scale_max    = 200.0,
    min_triang_angle_deg        = 2.0,
    max_pnp_matches             = 600,
    max_pnp_per_ref             = 50,
    max_reproj_err_px           = 20.0,
    max_pnp_median_px           = 12.0,
    pose_continuity_max_rot_deg = 35.0,
    ba_max_iter_local  = 500,
    ba_max_iter_global = 300,
    n_global_passes    = 1,
)


def _load_K(params_path):
    with open(params_path) as f:
        data = json.load(f)
    intr = data['intrinsics'] if isinstance(data, dict) and 'intrinsics' in data else data
    return np.array(intr, dtype=np.float64)


def _rot_deg(R1, R2):
    dR = R1 @ R2.T
    return float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))


def run_sfm(correspondences_dir, output_dir, params_path, n_images, cfg=None, verbose=False):
    """Run robust incremental SfM.  Returns a small summary dict."""
    C = dict(DEFAULTS)
    if cfg:
        C.update(cfg)
    np.random.seed(C['random_seed'])

    K = _load_K(params_path)
    N = min(int(C['max_images']) + 1, n_images)
    BOOT = int(C['bootstrap_cam'])
    SKIP = set(int(x) for x in C['skip_cams'])
    assert BOOT < N, f"bootstrap_cam {BOOT} >= N {N}"

    out = output_dir
    CORR_OUT = os.path.join(out, 'filterted_correspondences')
    PTS_OUT  = os.path.join(out, '3D_points')
    os.makedirs(CORR_OUT, exist_ok=True)
    os.makedirs(PTS_OUT, exist_ok=True)

    # ── Build image_dictionary from the pre-indexed correspondence dir ──────
    # image_dictionary[j] = list of "i_j.txt" files with i<j (j = larger index)
    image_dictionary = defaultdict(list)
    for fn in sorted(os.listdir(correspondences_dir)):
        if not fn.endswith('.txt'):
            continue
        parts = fn[:-4].split('_')
        if len(parts) != 2:
            continue
        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        i, j = min(a, b), max(a, b)
        if j >= N or i == j:
            continue
        image_dictionary[j].append(f"{i}_{j}.txt")

    triangulation = Triangulation()
    f_matrix      = FundamentalMatrix()
    pnp           = PnpRansac()
    point_filter  = PointFilter()
    ba = BundleAdjustment(ba_loss=C['ba_loss'],
                          ba_f_scale_mult=C['ba_f_scale_mult'],
                          ba_f_scale_min=C['ba_f_scale_min'],
                          ba_f_scale_max=C['ba_f_scale_max'])

    R_set = [None] * N
    C_set = [None] * N
    _cam_db = {}                 # cam_id -> (pts2d (M,2), pts3d (M,3))
    _fransac_cache = {}

    def load_corr(path):
        a = np.array(load_correspondences(path))
        if a.ndim == 2:
            a = a.reshape(-1, 2, 2)
        return a

    def cam_db_update(id1, id2, filt, Xr):
        for cam_id, p2d in [(id1, filt[:, 0, :]), (id2, filt[:, 1, :])]:
            if cam_id in _cam_db:
                o2, o3 = _cam_db[cam_id]
                _cam_db[cam_id] = (np.vstack([o2, p2d]), np.vstack([o3, Xr[:, :3]]))
            else:
                _cam_db[cam_id] = (p2d.copy(), Xr[:, :3].copy())

    def reproj_mask(R1, C1, R2, C2, X, p1, p2, max_err):
        out_mask = np.ones(len(X), bool)
        for R, Cc, p in [(R1, C1, p1), (R2, C2, p2)]:
            P = get_projection_matrix(K, R, Cc)
            Xh = np.hstack([X[:, :3], np.ones((len(X), 1))])
            pr = (P @ Xh.T).T
            ok = np.abs(pr[:, 2]) > 1e-10
            uv = np.full((len(X), 2), np.inf)
            uv[ok] = pr[ok, :2] / pr[ok, 2:3]
            out_mask &= np.linalg.norm(uv - p, axis=1) < max_err
        return out_mask

    def get_fransac(fname):
        if fname in _fransac_cache:
            return _fransac_cache[fname]
        corrs = load_corr(os.path.join(correspondences_dir, fname))
        if corrs.shape[0] < 8:
            _fransac_cache[fname] = None
            return None
        _, filt = f_matrix.get_ransac_fundamental_matrix(
            corrs, C['ransac_iters_f'], C['ransac_thresh_f'])
        _fransac_cache[fname] = filt
        return filt

    def triangulate_pair(fname, boot_reproj=False):
        """Triangulate + filter + save one pair. Returns n_points saved."""
        i, j = map(int, fname[:-4].split('_'))
        if R_set[i] is None or R_set[j] is None:
            return 0
        filt = get_fransac(fname)
        if filt is None or filt.shape[0] < 8:
            return 0
        p1, p2 = filt[:, 0, :], filt[:, 1, :]
        X = triangulation.linear_triangulation(K, C_set[i], R_set[i], C_set[j], R_set[j], p1, p2)
        m = point_filter.filter_mask(R_set[i], C_set[i], R_set[j], C_set[j],
                                     X, C['min_triang_angle_deg'])
        if m.sum() == 0:
            return 0
        X, filt = X[m], filt[m]
        p1, p2 = filt[:, 0, :], filt[:, 1, :]
        Xr = triangulation.refine_3d_points(K, C_set[i], R_set[i], C_set[j], R_set[j], p1, p2, X)
        thr = max(C['max_reproj_err_px'], 30.0) if boot_reproj else C['max_reproj_err_px']
        rm = reproj_mask(R_set[i], C_set[i], R_set[j], C_set[j], Xr, p1, p2, thr)
        if rm.sum() == 0:
            return 0
        Xr, filt = Xr[rm], filt[rm]
        np.savetxt(os.path.join(CORR_OUT, fname), filt.reshape(filt.shape[0], -1))
        np.savetxt(os.path.join(PTS_OUT, fname), Xr)
        cam_db_update(i, j, filt, Xr)
        return len(Xr)

    def rebuild_cam_db():
        _cam_db.clear()
        pts_files = set(os.listdir(PTS_OUT))
        for fn in sorted(os.listdir(CORR_OUT)):
            if fn not in pts_files:
                continue
            try:
                fc = np.loadtxt(os.path.join(CORR_OUT, fn))
                pts = np.loadtxt(os.path.join(PTS_OUT, fn))
                if fc.ndim == 1: fc = fc.reshape(1, -1)
                if pts.ndim == 1: pts = pts.reshape(1, -1)
                if fc.shape[0] != pts.shape[0] or fc.shape[0] == 0:
                    continue
                i, j = map(int, fn[:-4].split('_'))
                cam_db_update(i, j, fc.reshape(fc.shape[0], 2, 2), pts)
            except Exception:
                pass

    def cleanup_cam_db():
        for cam_id in list(_cam_db.keys()):
            if cam_id >= N or R_set[cam_id] is None:
                continue
            p2, p3 = _cam_db[cam_id]
            if len(p2) == 0:
                continue
            P = get_projection_matrix(K, R_set[cam_id], C_set[cam_id])
            Xh = np.hstack([p3[:, :3], np.ones((len(p3), 1))])
            pr = (P @ Xh.T).T
            ok = np.abs(pr[:, 2]) > 1e-10
            uv = np.full((len(p3), 2), np.inf)
            uv[ok] = pr[ok, :2] / pr[ok, 2:3]
            keep = np.linalg.norm(uv - p2, axis=1) < C['max_reproj_err_px']
            if (~keep).any():
                _cam_db[cam_id] = (p2[keep], p3[keep])

    def retriangulate(cam_indices):
        cam_set = set(cam_indices)
        for fn in sorted(os.listdir(CORR_OUT)):
            if not fn.endswith('.txt'):
                continue
            i, j = map(int, fn[:-4].split('_'))
            if (i not in cam_set and j not in cam_set) or i >= N or j >= N:
                continue
            if R_set[i] is None or R_set[j] is None:
                continue
            try:
                fc = np.loadtxt(os.path.join(CORR_OUT, fn))
                if fc.ndim == 1: fc = fc.reshape(1, -1)
                if fc.shape[0] < 2:
                    continue
                filt = fc.reshape(fc.shape[0], 2, 2)
                p1, p2 = filt[:, 0, :], filt[:, 1, :]
                X = triangulation.linear_triangulation(K, C_set[i], R_set[i], C_set[j], R_set[j], p1, p2)
                m = point_filter.filter_mask(R_set[i], C_set[i], R_set[j], C_set[j],
                                             X, C['min_triang_angle_deg'])
                if m.sum() == 0:
                    continue
                X, filt = X[m], filt[m]
                p1, p2 = filt[:, 0, :], filt[:, 1, :]
                Xr = triangulation.refine_3d_points(K, C_set[i], R_set[i], C_set[j], R_set[j], p1, p2, X)
                rm = reproj_mask(R_set[i], C_set[i], R_set[j], C_set[j], Xr, p1, p2, C['max_reproj_err_px'])
                if rm.sum() == 0:
                    continue
                Xr, filt = Xr[rm], filt[rm]
                np.savetxt(os.path.join(CORR_OUT, fn), filt.reshape(filt.shape[0], -1))
                np.savetxt(os.path.join(PTS_OUT, fn), Xr)
            except Exception:
                pass

    def local_ba(window, max_iter, loss_override=None):
        before = {i: R_set[i].copy() for i in window if R_set[i] is not None}
        ba.run(R_set, C_set, K, CORR_OUT, PTS_OUT,
               cam_indices=window, max_iter=max_iter, verbose=verbose,
               loss_override=loss_override)
        for bi in window[1:]:
            if bi in before and R_set[bi] is not None and _rot_deg(R_set[bi], before[bi]) > 45.0:
                R_set[bi] = before[bi].copy()
        retriangulate(window)
        rebuild_cam_db()
        cleanup_cam_db()

    # camera 0 defines the world frame
    R_set[0] = np.eye(3)
    C_set[0] = np.zeros(3)

    # two-view bootstrap (cameras 0 and BOOT)
    boot_file = f"0_{BOOT}.txt"
    boot_path = os.path.join(correspondences_dir, boot_file)
    if not os.path.exists(boot_path):
        raise FileNotFoundError(f"Bootstrap pair {boot_file} not found in {correspondences_dir}")
    corrs_boot = load_corr(boot_path)
    # Calibrated 5-point essential-matrix estimate (cv2.findEssentialMat) is far
    # more accurate for relative pose than the 8-point F->E path on sparse SIFT
    # matches (0.3deg vs 11deg observed).  Use the RANSAC inlier set for both the
    # pose and the bootstrap triangulation so they stay consistent.
    p1b = corrs_boot[:, 0, :].astype(np.float64)
    p2b = corrs_boot[:, 1, :].astype(np.float64)
    E, emask = cv2.findEssentialMat(p1b, p2b, K.astype(np.float64),
                                    method=cv2.RANSAC, prob=0.9999, threshold=1.0)
    if E is None:
        raise RuntimeError("Bootstrap failed: findEssentialMat returned None")
    emask = emask.ravel().astype(bool)
    filtered = corrs_boot[emask]
    if filtered.shape[0] < 8:
        raise RuntimeError(f"Bootstrap failed: only {filtered.shape[0]} E inliers")
    _fransac_cache[boot_file] = filtered
    _, R_boot, t_boot, _ = cv2.recoverPose(E, p1b[emask], p2b[emask],
                                            K.astype(np.float64))
    R_boot = R_boot.copy()
    C_boot = (-R_boot.T @ t_boot.ravel()).copy()
    R_set[BOOT], C_set[BOOT] = R_boot, C_boot
    triangulate_pair(boot_file, boot_reproj=True)

    # Bootstrap BA + guards
    R_b0, C_b0 = R_boot.copy(), C_boot.copy()
    bl_before = float(np.linalg.norm(C_b0))
    ba.run(R_set, C_set, K, CORR_OUT, PTS_OUT, cam_indices=[0, BOOT],
           max_iter=C['ba_max_iter_local'], verbose=verbose,
           loss_override=C['ba_loss_bootstrap'])
    if _rot_deg(R_set[BOOT], R_b0) > 25.0:
        R_set[BOOT] = R_b0.copy()
    bl_after = float(np.linalg.norm(C_set[BOOT]))
    if bl_after < 0.5 * bl_before:
        sc = bl_before / max(bl_after, 1e-9)
        C_set[BOOT] = C_set[BOOT] * sc
        try:
            sp = np.loadtxt(os.path.join(PTS_OUT, boot_file))
            sp[:, :3] *= sc
            np.savetxt(os.path.join(PTS_OUT, boot_file), sp)
        except Exception:
            pass
    rebuild_cam_db()

    # register the remaining cameras one by one
    order = [i for i in range(1, N) if i != BOOT and i not in SKIP]
    for img_i in order:
        files = image_dictionary.get(img_i, [])
        if not files:
            prev = next((k for k in range(img_i - 1, -1, -1) if R_set[k] is not None), None)
            if prev is not None:
                R_set[img_i], C_set[img_i] = R_set[prev].copy(), C_set[prev].copy()
            else:
                R_set[img_i], C_set[img_i] = np.eye(3), np.zeros(3)
            continue

        all_3d, all_2d = [], []
        for fn in files:
            j = int(fn.split('_')[0])
            if j >= img_i or j in SKIP:
                continue
            filt = None
            cache = os.path.join(CORR_OUT, fn)
            if os.path.exists(cache):
                try:
                    fc = np.loadtxt(cache)
                    if fc.ndim == 1: fc = fc.reshape(1, -1)
                    if fc.shape[0] >= 2 and fc.shape[1] >= 4:
                        filt = fc.reshape(fc.shape[0], 2, 2)
                except Exception:
                    filt = None
            if filt is None:
                filt = get_fransac(fn)
            if filt is None or filt.shape[0] < 8:
                continue
            pts_j, pts_i = filt[:, 0, :], filt[:, 1, :]
            if j not in _cam_db or _cam_db[j][0].shape[0] == 0:
                continue
            db_2d, db_3d = _cam_db[j]
            tree = KDTree(db_2d)
            d, idx = tree.query(pts_j)
            mask = d < C['match_radius_px']
            if mask.sum() == 0:
                continue
            m3, m2 = db_3d[idx[mask]], pts_i[mask]
            if m3.shape[0] > C['max_pnp_per_ref']:
                sel = np.random.choice(m3.shape[0], C['max_pnp_per_ref'], replace=False)
                m3, m2 = m3[sel], m2[sel]
            all_3d.append(m3)
            all_2d.append(m2)

        pnp_ok = False
        if all_3d:
            X_pnp, x_pnp = np.vstack(all_3d), np.vstack(all_2d)
            if X_pnp.shape[0] > C['max_pnp_matches']:
                sel = np.random.choice(X_pnp.shape[0], C['max_pnp_matches'], replace=False)
                X_pnp, x_pnp = X_pnp[sel], x_pnp[sel]
            if X_pnp.shape[0] >= 6:
                res = pnp.get_refined_pose(K, X_pnp, x_pnp, C['pnp_iters'], C['pnp_thresh_px'])
                if res is not None:
                    R2, C2 = res
                    if abs(np.linalg.det(R2) - 1.0) < 0.1:
                        P = get_projection_matrix(K, R2, C2)
                        Xh = np.hstack([X_pnp[:, :3], np.ones((len(X_pnp), 1))])
                        pr = (P @ Xh.T).T
                        ok = np.abs(pr[:, 2]) > 1e-10
                        uv = np.full((len(X_pnp), 2), np.inf)
                        uv[ok] = pr[ok, :2] / pr[ok, 2:3]
                        med = float(np.median(np.linalg.norm(uv - x_pnp, axis=1)))
                        last = next((k for k in range(img_i - 1, -1, -1) if R_set[k] is not None), None)
                        cont_ok = True
                        if last is not None and _rot_deg(R2, R_set[last]) > C['pose_continuity_max_rot_deg']:
                            cont_ok = False
                        if med <= C['max_pnp_median_px'] and cont_ok:
                            R_set[img_i], C_set[img_i] = R2, C2
                            pnp_ok = True

        if not pnp_ok:
            _pnp_fallback_recover(img_i, files, R_set, C_set, _cam_db, SKIP,
                                  get_fransac, K, C)

        for fn in files:
            i2, j2 = map(int, fn[:-4].split('_'))
            if i2 < N and j2 < N and R_set[i2] is not None and R_set[j2] is not None:
                if not (os.path.exists(os.path.join(CORR_OUT, fn))
                        and os.path.exists(os.path.join(PTS_OUT, fn))):
                    triangulate_pair(fn)

        valid = [i for i in range(N) if R_set[i] is not None]
        if len(valid) >= 2 and (len(valid) % C['ba_interval'] == 0 or img_i == order[-1]):
            window = valid[max(0, len(valid) - C['ba_local_window']):]
            local_ba(window, C['ba_max_iter_local'])

    # final global bundle adjustment
    # Multiple passes (BA -> retriangulate -> BA) progressively reduce residual
    # incremental drift on the later cameras of the orbital trajectory.
    valid_final = [i for i in range(N) if R_set[i] is not None and i not in SKIP]
    for _ in range(int(C.get('n_global_passes', 1))):
        if len(valid_final) >= 2:
            local_ba(valid_final, C['ba_max_iter_global'])

    # Fill skipped / unregistered cameras
    for i in range(N):
        if R_set[i] is None:
            if i in SKIP:
                R_set[i], C_set[i] = np.eye(3), np.zeros(3)
            else:
                prev = next((k for k in range(i - 1, -1, -1)
                             if R_set[k] is not None and k not in SKIP), None)
                if prev is not None:
                    R_set[i], C_set[i] = R_set[prev].copy(), C_set[prev].copy()
                else:
                    R_set[i], C_set[i] = np.eye(3), np.zeros(3)

    np.savez(os.path.join(out, 'poses.npz'),
             R_set=np.array(R_set), C_set=np.array(C_set),
             skip_cams=np.array(sorted(SKIP), dtype=np.int32))
    with open(os.path.join(out, 'run_config.json'), 'w') as f:
        json.dump({**C, 'skip_cams': sorted(SKIP), 'N': N,
                   'correspondences_dir': correspondences_dir}, f, indent=2)

    n_pts = sum(len(np.atleast_2d(np.loadtxt(os.path.join(PTS_OUT, f))))
                for f in os.listdir(PTS_OUT) if f.endswith('.txt'))
    return {'n_cams': N, 'n_registered': len(valid_final), 'n_3d_pts': int(n_pts),
            'output_dir': out}


def _pnp_fallback_recover(img_i, files, R_set, C_set, _cam_db, SKIP, get_fransac, K, C):
    """E-decomposition fallback from the NEAREST registered camera with
    scene-depth cheirality disambiguation (mirrors run_sfm.py)."""
    prior = sorted(
        [(int(f.split('_')[0]), f) for f in files
         if int(f.split('_')[0]) < img_i
         and int(f.split('_')[0]) not in SKIP
         and R_set[int(f.split('_')[0])] is not None],
        key=lambda x: -x[0])
    fb_j, filt_sel = -1, None
    for j, f in prior:
        ft = get_fransac(f)
        if ft is not None and ft.shape[0] >= 20:
            fb_j, filt_sel = j, ft
            break
    if filt_sel is None:
        lr = next((k for k in range(img_i - 1, -1, -1) if R_set[k] is not None), 0)
        R_set[img_i] = (R_set[lr] if R_set[lr] is not None else np.eye(3)).copy()
        C_set[img_i] = (C_set[lr] if C_set[lr] is not None else np.zeros(3)).copy()
        return
    R_ref, C_ref = R_set[fb_j], C_set[fb_j]
    pts_ref, pts_cur = filt_sel[:, 0, :].astype(np.float64), filt_sel[:, 1, :].astype(np.float64)
    Kc = K.astype(np.float64)
    E_cv, _ = cv2.findEssentialMat(pts_ref, pts_cur, Kc, method=cv2.RANSAC,
                                   prob=0.999, threshold=1.0)
    if E_cv is None:
        lr = next((k for k in range(img_i - 1, -1, -1) if R_set[k] is not None), 0)
        R_set[img_i] = R_set[lr].copy(); C_set[img_i] = C_set[lr].copy()
        return

    def recover(p1, p2):
        n, Rr, tr, _ = cv2.recoverPose(E_cv, p1.reshape(-1, 1, 2), p2.reshape(-1, 1, 2), Kc)
        Cr = -(Rr.T @ tr.flatten())
        return Rr @ R_ref, C_ref + R_ref.T @ Cr, n

    Rg1, Cg1, n1 = recover(pts_ref, pts_cur)
    Rg2, Cg2, n2 = recover(pts_cur, pts_ref)

    def scene_depth(Rg, Cg):
        if not _cam_db:
            return 1.0
        a3 = [v[1][:, :3] for v in _cam_db.values() if v[1].shape[0] > 0]
        if not a3:
            return 1.0
        centroid = np.vstack(a3).mean(0)
        return float(Rg[2, :] @ (centroid - Cg))

    sd1, sd2 = scene_depth(Rg1, Cg1), scene_depth(Rg2, Cg2)
    if sd1 >= 0 and sd2 < 0:
        R_set[img_i], C_set[img_i] = Rg1, Cg1
    elif sd2 >= 0 and sd1 < 0:
        R_set[img_i], C_set[img_i] = Rg2, Cg2
    else:
        R_set[img_i], C_set[img_i] = (Rg1, Cg1) if n1 >= n2 else (Rg2, Cg2)
