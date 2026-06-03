#!/usr/bin/env python3
"""Dashboard for a reconstruction: estimated vs ground-truth camera trajectories,
the depth-coloured point cloud, top-down/side views, and a Procrustes-aligned
per-camera position-error chart. Writes an interactive HTML and a PNG.

    python visualize_results.py                       # default result (runs/box)
    python visualize_results.py --result runs/box
    python visualize_results.py --no-show             # save PNG+HTML, no window
"""
import os, sys, glob, json, argparse
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from config import GT_PARAMS, IMAGE_DIR as IMG_DIR

ap = argparse.ArgumentParser()
ap.add_argument('--result', default='runs/box',
                help='result dir with poses.npz + 3D_points/')
ap.add_argument('--no-show', action='store_true', help='save PNG+HTML only, no window')
args = ap.parse_args()

RES = os.path.join(ROOT, args.result) if not os.path.isabs(args.result) else args.result
POINTS_DIR = os.path.join(RES, '3D_points')
POSES_FILE = os.path.join(RES, 'poses.npz')
OUT_HTML = os.path.join(RES, 'sfm_3d.html')
OUT_PNG = os.path.join(RES, 'sfm_results.png')

if not os.path.exists(POSES_FILE):
    print(f"Poses not found: {POSES_FILE}\nRun  python run_pipeline.py  first.")
    sys.exit(1)

data = np.load(POSES_FILE)
R_set, C_set = data['R_set'], data['C_set']
n_cams = len(R_set)
print(f"Loaded {n_cams} estimated camera poses from {RES}")

# ── GT poses ────────────────────────────────────────────────────────────────
gt_centers = None
try:
    gt = json.load(open(GT_PARAMS))
    extr = gt['extrinsics']
    imgs = sorted(f for f in os.listdir(IMG_DIR) if f.lower().endswith(('.jpg', '.png')))
    gt_centers = []
    for i in range(n_cams):
        fn = imgs[i] if i < len(imgs) else None
        if fn and fn in extr:
            M = np.array(extr[fn], float); R = M[:3, :3]
            gt_centers.append(-R.T @ M[:3, 3])
        else:
            gt_centers.append(np.full(3, np.nan))
    gt_centers = np.array(gt_centers)
    print(f"Loaded {np.sum(~np.isnan(gt_centers[:,0]))} GT poses.")
except Exception as e:
    print(f"GT not loaded: {e}")

# ── 3-D points ────────────────────────────────────────────────────────────────
all_points = []
for txt in sorted(glob.glob(os.path.join(POINTS_DIR, '*.txt'))):
    try:
        pts = np.loadtxt(txt)
        if pts.ndim == 1:
            pts = pts.reshape(1, -1)
        if pts.shape[1] >= 3:
            all_points.append(pts[:, :3])
    except Exception:
        pass
if not all_points:
    print("No 3-D point files found.")
    sys.exit(1)
all_points = np.vstack(all_points)
all_points = all_points[np.all(np.isfinite(all_points), axis=1)]
print(f"Total 3-D points: {all_points.shape[0]}")

# KNN statistical outlier removal
from scipy.spatial import KDTree
tree = KDTree(all_points)
d, _ = tree.query(all_points, k=21)
md = d[:, 1:].mean(1)
all_points = all_points[md <= md.mean() + 3.0 * md.std()]
# camera-proximity filter
ctr = np.nanmedian(C_set, axis=0)
spread = float(np.nanmedian(np.linalg.norm(C_set - ctr, axis=1)))
rad = max(spread * 15, 20.0)
clean = all_points[np.linalg.norm(all_points - ctr, axis=1) <= rad]
print(f"Clean points: {clean.shape[0]}")

# ── Plotly interactive 3-D ────────────────────────────────────────────────────
try:
    import plotly.graph_objects as go
    step = max(1, clean.shape[0] // 12000)
    pp = clean[::step]
    zn = (pp[:, 2] - pp[:, 2].min()) / (np.ptp(pp[:, 2]) + 1e-9)
    traces = [go.Scatter3d(x=pp[:, 0], y=pp[:, 1], z=pp[:, 2], mode='markers',
                           marker=dict(size=1.5, color=zn, colorscale='Viridis',
                                       opacity=0.6, showscale=True,
                                       colorbar=dict(title='Depth')), name='3-D points')]
    traces.append(go.Scatter3d(x=C_set[:, 0], y=C_set[:, 1], z=C_set[:, 2],
                               mode='lines+markers+text', line=dict(color='red', width=3),
                               marker=dict(size=6, color='red', symbol='diamond'),
                               text=[str(i) for i in range(n_cams)],
                               textposition='top center', name='Estimated cameras'))
    if gt_centers is not None:
        v = ~np.isnan(gt_centers[:, 0])
        traces.append(go.Scatter3d(x=gt_centers[v, 0], y=gt_centers[v, 1], z=gt_centers[v, 2],
                                   mode='lines+markers+text', line=dict(color='blue', width=3, dash='dash'),
                                   marker=dict(size=6, color='blue', symbol='square'),
                                   text=[str(i) for i in np.where(v)[0]],
                                   textposition='top center', name='GT cameras'))
    layout = go.Layout(title='SfM 3-D Reconstruction (drag=rotate, scroll=zoom)',
                       scene=dict(aspectmode='data', bgcolor='rgb(20,20,30)'),
                       paper_bgcolor='rgb(20,20,30)', font_color='white')
    fig = go.Figure(traces, layout)
    fig.write_html(OUT_HTML, include_plotlyjs='cdn')
    print(f"Interactive 3-D saved to: {OUT_HTML}")
    if not args.no_show:
        try:
            fig.show()
        except Exception:
            pass
except ImportError:
    print("[INFO] plotly not available (pip install plotly)")

# ── matplotlib 4-panel dashboard ──────────────────────────────────────────────
import matplotlib
if args.no_show:
    matplotlib.use('Agg')
else:
    try:
        matplotlib.use('TkAgg')
    except Exception:
        matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa

fig = plt.figure(figsize=(20, 14))
fig.suptitle('SfM Pipeline Results (fresh SIFT + tracks + L2 BA)', fontsize=16, fontweight='bold')
step = max(1, clean.shape[0] // 6000)
pts = clean[::step]

ax1 = fig.add_subplot(2, 2, 1, projection='3d')
ax1.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c=pts[:, 2], cmap='viridis', alpha=0.4)
ax1.scatter(C_set[:, 0], C_set[:, 1], C_set[:, 2], s=100, c='red', marker='^',
            edgecolors='black', linewidth=0.5, label='Estimated')
ax1.plot(C_set[:, 0], C_set[:, 1], C_set[:, 2], 'r-', lw=1.5, alpha=0.7)
if gt_centers is not None:
    v = ~np.isnan(gt_centers[:, 0])
    ax1.scatter(gt_centers[v, 0], gt_centers[v, 1], gt_centers[v, 2], s=100, c='blue',
                marker='s', edgecolors='black', linewidth=0.5, label='GT')
    ax1.plot(gt_centers[v, 0], gt_centers[v, 1], gt_centers[v, 2], 'b--', lw=1.5, alpha=0.7)
ax1.set_title('3-D Reconstruction'); ax1.legend(fontsize=8)
ax1.set_xlabel('X'); ax1.set_ylabel('Y'); ax1.set_zlabel('Z')

ax2 = fig.add_subplot(2, 2, 2)
ax2.scatter(pts[:, 0], pts[:, 2], s=0.5, c='gray', alpha=0.3)
ax2.plot(C_set[:, 0], C_set[:, 2], 'r-o', ms=6, label='Estimated')
if gt_centers is not None:
    ax2.plot(gt_centers[v, 0], gt_centers[v, 2], 'b--s', ms=6, label='GT')
ax2.set_title('Top-Down (X-Z)'); ax2.legend(fontsize=8); ax2.grid(alpha=0.3); ax2.set_aspect('equal')

ax3 = fig.add_subplot(2, 2, 3)
ax3.scatter(pts[:, 2], pts[:, 1], s=0.5, c='gray', alpha=0.3)
ax3.plot(C_set[:, 2], C_set[:, 1], 'r-o', ms=6, label='Estimated')
if gt_centers is not None:
    ax3.plot(gt_centers[v, 2], gt_centers[v, 1], 'b--s', ms=6, label='GT')
ax3.set_title('Side (Z-Y)'); ax3.legend(fontsize=8); ax3.grid(alpha=0.3); ax3.set_aspect('equal')

ax4 = fig.add_subplot(2, 2, 4)
if gt_centers is not None and np.any(~np.isnan(gt_centers[:, 0])):
    v = ~np.isnan(gt_centers[:, 0])
    est, gtc = C_set[v].copy(), gt_centers[v].copy()
    mu_e, mu_g = est.mean(0), gtc.mean(0)
    H = (est - mu_e).T @ (gtc - mu_g)
    U, S, Vt = np.linalg.svd(H)
    Ra = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
    sa = np.trace(Ra @ H) / np.trace((est - mu_e).T @ (est - mu_e))
    ea = sa * ((est - mu_e) @ Ra.T) + mu_g
    err = np.linalg.norm(ea - gtc, axis=1)
    ax4.bar(np.where(v)[0], err, color='salmon', edgecolor='darkred')
    ax4.set_title(f'Camera Position Error (mean={err.mean():.3f})')
    ax4.set_xlabel('Camera'); ax4.set_ylabel('Error (Procrustes)'); ax4.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=150, bbox_inches='tight')
print(f"Dashboard saved to: {OUT_PNG}")
if not args.no_show:
    try:
        plt.show()
    except Exception:
        pass
