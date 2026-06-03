"""Feature tracks and a track-based global bundle adjustment.

The incremental engine triangulates each image pair on its own, so a physical
point becomes several two-view points and distant cameras stay only loosely
connected. A track instead groups every observation of one point across all the
images that see it, and bundle adjustment then optimises a single 3D point per
track against all of its observations. On the box's out-and-back trajectory this
ties the returning cameras back to the early ones and removes the drift.

Tracks are recovered without re-running feature detection: a SIFT keypoint keeps
the same pixel coordinate in every pair it appears in, so hashing coordinates and
running union-find over the correspondence files reconstructs the tracks. The
refinement reads an existing run's poses, triangulates each track, runs the
global bundle adjustment, and writes the result in the same layout as the engine.
"""
import os, json
from collections import defaultdict

import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from config import load_K


# ───────────────────────── track construction ──────────────────────────────
class _UF:
    def __init__(self):
        self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[ra] = rb


def _key(img, x, y):
    return (img, round(float(x), 1), round(float(y), 1))


def build_tracks(corr_dir, min_len=2, max_len=None):
    """Union-find tracks from pairwise correspondence files (pixel identity)."""
    uf = _UF()
    obs = {}                      # node -> (img, x, y)
    for fn in sorted(os.listdir(corr_dir)):
        if not fn.endswith('.txt'):
            continue
        try:
            i, j = map(int, fn[:-4].split('_'))
        except ValueError:
            continue
        arr = np.loadtxt(os.path.join(corr_dir, fn))
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.size == 0 or arr.shape[1] < 4:
            continue
        for x1, y1, x2, y2 in arr[:, :4]:
            a = _key(i, x1, y1)
            b = _key(j, x2, y2)
            obs[a] = (i, x1, y1)
            obs[b] = (j, x2, y2)
            uf.union(a, b)

    groups = defaultdict(dict)
    for node, (img, x, y) in obs.items():
        r = uf.find(node)
        # one observation per image per track (keep first; dup = same pixel)
        groups[r].setdefault(img, (float(x), float(y)))

    tracks = [g for g in groups.values()
              if len(g) >= min_len and (max_len is None or len(g) <= max_len)]
    return tracks


# ───────────────────────── multi-view triangulation ────────────────────────
def _proj(K, R, C):
    return K @ np.hstack([R, (-R @ C.reshape(3, 1))])


def triangulate_track(track, R_set, C_set, K, skip):
    """Linear multi-view DLT from all registered views of the track."""
    rows = []
    for img, (x, y) in track.items():
        if img >= len(R_set) or R_set[img] is None or img in skip:
            continue
        P = _proj(K, R_set[img], C_set[img])
        rows.append(x * P[2] - P[0])
        rows.append(y * P[2] - P[1])
    if len(rows) < 4:
        return None
    A = np.array(rows)
    _, _, Vt = np.linalg.svd(A)
    X = Vt[-1]
    if abs(X[3]) < 1e-10:
        return None
    return X[:3] / X[3]


# ───────────────────────── track-based global BA ───────────────────────────
def _rodrigues(rv):
    R, _ = cv2.Rodrigues(rv.reshape(3, 1))
    return R


def track_global_ba(R_set, C_set, K, tracks, track_pts, free_cams,
                    max_iter=200, loss='huber', f_scale=4.0, verbose=True):
    """Optimise free-camera poses + track 3D points over all observations.

    Anchor cameras (those not in free_cams) stay fixed.  Returns updated
    R_set, C_set, track_pts.
    """
    cam_idx = {c: k for k, c in enumerate(free_cams)}
    nC = len(free_cams)

    # observations: (cam, track_id, u, v)
    obs_cam, obs_trk, obs_uv = [], [], []
    for t, tr in enumerate(tracks):
        if track_pts[t] is None:
            continue
        for img, (x, y) in tr.items():
            if img >= len(R_set) or R_set[img] is None:
                continue
            obs_cam.append(img)
            obs_trk.append(t)
            obs_uv.append((x, y))
    obs_uv = np.array(obs_uv)
    n_obs = len(obs_uv)

    valid_tracks = sorted({t for t in obs_trk})
    trk_idx = {t: k for k, t in enumerate(valid_tracks)}
    nP = len(valid_tracks)

    # initial param vector
    p0 = np.zeros(nC * 6 + nP * 3)
    for c in free_cams:
        rv, _ = cv2.Rodrigues(R_set[c])
        p0[cam_idx[c] * 6: cam_idx[c] * 6 + 3] = rv.ravel()
        p0[cam_idx[c] * 6 + 3: cam_idx[c] * 6 + 6] = C_set[c]
    for t in valid_tracks:
        p0[nC * 6 + trk_idx[t] * 3: nC * 6 + trk_idx[t] * 3 + 3] = track_pts[t]

    # fixed anchor cams
    fixedR = {c: R_set[c] for c in range(len(R_set))
              if R_set[c] is not None and c not in cam_idx}
    fixedC = {c: C_set[c] for c in fixedR}

    Kf = K.astype(np.float64)
    fx, fy, cx, cy = Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2]
    ptbase = nC * 6

    # Precompute per-observation index arrays for a fully vectorised residual.
    obs_cam_a = np.array(obs_cam)
    obs_ptlocal = np.array([trk_idx[t] for t in obs_trk])     # 0..nP-1
    all_cams = sorted(set(obs_cam))
    free_set = set(free_cams)

    def residuals(p):
        # assemble R,C for every camera that appears in observations
        R_all = {}
        C_all = {}
        for cam in all_cams:
            if cam in free_set:
                b = cam_idx[cam] * 6
                R_all[cam] = _rodrigues(p[b:b + 3])
                C_all[cam] = p[b + 3:b + 6]
            else:
                R_all[cam] = fixedR[cam]
                C_all[cam] = fixedC[cam]
        Rs = np.stack([R_all[c] for c in obs_cam_a])          # (N,3,3)
        Cs = np.stack([C_all[c] for c in obs_cam_a])          # (N,3)
        pts = p[ptbase:].reshape(nP, 3)[obs_ptlocal]          # (N,3)
        Xc = np.einsum('nij,nj->ni', Rs, pts - Cs)            # (N,3)
        z = Xc[:, 2]
        bad = np.abs(z) < 1e-9
        z = np.where(bad, 1.0, z)
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
        ru = np.where(bad, 1e3, u - obs_uv[:, 0])
        rv = np.where(bad, 1e3, v - obs_uv[:, 1])
        res = np.empty(n_obs * 2)
        res[0::2] = ru
        res[1::2] = rv
        return res

    # sparsity
    A = lil_matrix((n_obs * 2, len(p0)), dtype=int)
    ptbase = nC * 6
    for o in range(n_obs):
        cam = obs_cam[o]
        if cam in cam_idx:
            b = cam_idx[cam] * 6
            A[2 * o, b:b + 6] = 1
            A[2 * o + 1, b:b + 6] = 1
        pb = ptbase + trk_idx[obs_trk[o]] * 3
        A[2 * o, pb:pb + 3] = 1
        A[2 * o + 1, pb:pb + 3] = 1

    r0 = residuals(p0)
    if verbose:
        print(f"  [track-BA] cams={nC} tracks={nP} obs={n_obs} "
              f"RMS_before={np.sqrt(np.mean(r0**2)):.2f}px")
    sol = least_squares(residuals, p0, jac_sparsity=A, method='trf',
                        loss=loss, f_scale=f_scale, max_nfev=max_iter,
                        xtol=1e-12, ftol=1e-8, gtol=1e-8, verbose=0)
    r1 = residuals(sol.x)
    if verbose:
        print(f"  [track-BA] RMS_after={np.sqrt(np.mean(r1**2)):.2f}px")

    p = sol.x
    for c in free_cams:
        b = cam_idx[c] * 6
        R_set[c] = _rodrigues(p[b:b + 3])
        C_set[c] = p[b + 3:b + 6].copy()
    for t in valid_tracks:
        track_pts[t] = p[nC * 6 + trk_idx[t] * 3: nC * 6 + trk_idx[t] * 3 + 3].copy()
    return R_set, C_set, track_pts


# ───────────────────────── driver ──────────────────────────────────────────
def refine_with_tracks(src_run, out_dir, K=None, skip=None,
                       max_reproj_px=8.0, n_passes=2, loss='huber',
                       f_scale=4.0, verbose=True):
    """Take an existing pairwise run, build tracks, run track-based global BA,
    and write a refined result to out_dir."""
    if K is None:
        K = load_K()
    poses = np.load(os.path.join(src_run, 'poses.npz'), allow_pickle=False)
    R_set = [r.copy() for r in poses['R_set']]
    C_set = [c.copy() for c in poses['C_set']]
    skip = set(int(x) for x in poses['skip_cams']) if 'skip_cams' in poses else (skip or set())

    corr_dir = os.path.join(src_run, 'filterted_correspondences')
    tracks = build_tracks(corr_dir, min_len=2)
    lens = np.array([len(t) for t in tracks])
    if verbose:
        print(f"  built {len(tracks)} tracks  len: mean={lens.mean():.2f} "
              f"max={lens.max()} >=3:{int((lens>=3).sum())} >=4:{int((lens>=4).sum())}")

    valid = [i for i in range(len(R_set)) if R_set[i] is not None and i not in skip]
    free_cams = [c for c in valid if c != valid[0]]   # fix first valid cam (gauge)

    for it in range(n_passes):
        track_pts = [triangulate_track(t, R_set, C_set, K, skip) for t in tracks]
        # reproj filter per track point
        kept = 0
        for t, X in enumerate(track_pts):
            if X is None:
                continue
            errs = []
            for img, (x, y) in tracks[t].items():
                if img >= len(R_set) or R_set[img] is None or img in skip:
                    continue
                P = _proj(K, R_set[img], C_set[img])
                pr = P @ np.append(X, 1.0)
                if abs(pr[2]) < 1e-9:
                    errs.append(1e3); continue
                errs.append(np.hypot(pr[0]/pr[2]-x, pr[1]/pr[2]-y))
            if len(errs) == 0 or np.median(errs) > max_reproj_px:
                track_pts[t] = None
            else:
                kept += 1
        if verbose:
            print(f"  pass {it+1}: {kept} tracks pass reproj<{max_reproj_px}px")
        track_global_ba(R_set, C_set, K, tracks, track_pts, free_cams,
                       loss=loss, f_scale=f_scale, verbose=verbose)

    # final triangulation with optimised cameras
    track_pts = [triangulate_track(t, R_set, C_set, K, skip) for t in tracks]

    _write_outputs(out_dir, R_set, C_set, skip, tracks, track_pts, K, max_reproj_px)
    return {'n_tracks': len(tracks), 'out_dir': out_dir}


def _write_outputs(out_dir, R_set, C_set, skip, tracks, track_pts, K, max_reproj_px):
    """Write 3D_points/ + filterted_correspondences/ + poses.npz
    by expanding each track into its pairwise observations."""
    pts_dir = os.path.join(out_dir, '3D_points')
    fc_dir = os.path.join(out_dir, 'filterted_correspondences')
    for d in (pts_dir, fc_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    pair_pts = defaultdict(list)   # (i,j) -> list of (X, xi,yi, xj,yj)
    for t, X in enumerate(track_pts):
        if X is None:
            continue
        imgs = sorted(im for im in tracks[t]
                      if im < len(R_set) and R_set[im] is not None and im not in skip)
        # reproj gate
        ok = True
        for im in imgs:
            x, y = tracks[t][im]
            P = _proj(K, R_set[im], C_set[im])
            pr = P @ np.append(X, 1.0)
            if abs(pr[2]) < 1e-9 or np.hypot(pr[0]/pr[2]-x, pr[1]/pr[2]-y) > max_reproj_px * 2:
                ok = False; break
        if not ok:
            continue
        for a in range(len(imgs)):
            for b in range(a + 1, len(imgs)):
                i, j = imgs[a], imgs[b]
                xi, yi = tracks[t][i]; xj, yj = tracks[t][j]
                pair_pts[(i, j)].append((X, xi, yi, xj, yj))

    for (i, j), lst in pair_pts.items():
        X = np.array([r[0] for r in lst])
        fc = np.array([[r[1], r[2], r[3], r[4]] for r in lst])
        np.savetxt(os.path.join(pts_dir, f"{i}_{j}.txt"), X)
        np.savetxt(os.path.join(fc_dir, f"{i}_{j}.txt"), fc)

    np.savez(os.path.join(out_dir, 'poses.npz'),
             R_set=np.array(R_set), C_set=np.array(C_set),
             skip_cams=np.array(sorted(skip), dtype=np.int32))


if __name__ == '__main__':
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else 'runs/box_engine'
    out = sys.argv[2] if len(sys.argv) > 2 else 'runs/box'
    os.makedirs(out, exist_ok=True)
    refine_with_tracks(src, out)
    from eval_metrics import compute_metrics
    print(json.dumps(compute_metrics(out), indent=2))
