#!/usr/bin/env python3
"""End-to-end reconstruction: images -> correspondences -> poses + point cloud.

Four stages:
  1. SIFT correspondences from the images (reused if already present)
  2. incremental pose estimation (essential-matrix bootstrap, PnP, guarded BA)
  3. multi-view tracks linked across all images
  4. global bundle adjustment over the tracks (L2), then evaluate

    python run_pipeline.py                  # use the cached features/sift
    python run_pipeline.py --regen-features # rebuild the features first
    python run_pipeline.py --out runs/box
"""
import os, sys, json, time, argparse, shutil
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from pipelines.robust_sfm import run_sfm
from pipelines.tracks import refine_with_tracks
from eval_metrics import compute_metrics, R_GT, HAS_GT
from config import INTRINSICS, IMAGE_DIR

# Engine settings chosen by the parameter sweep (see run_experiments.py).
ENGINE_CFG = dict(bootstrap_cam=1, max_images=25, skip_cams=[2],
                  ba_interval=8, ba_local_window=12, ba_loss='huber',
                  ba_max_iter_local=500, ba_max_iter_global=300, n_global_passes=1)


def n_images():
    return len(sorted(f for f in os.listdir(IMAGE_DIR)
                      if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png'}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='features/sift')
    ap.add_argument('--out', default='runs/box')
    ap.add_argument('--regen-features', action='store_true')
    ap.add_argument('--track-passes', type=int, default=2)
    ap.add_argument('--max-images', type=int, default=ENGINE_CFG['max_images'],
                    help='how many images to reconstruct (default: the box subset)')
    ap.add_argument('--skip-cams', default='2',
                    help='comma-separated camera indices to ignore, or "" for none')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    cfg = dict(ENGINE_CFG, max_images=a.max_images,
               skip_cams=[int(x) for x in a.skip_cams.split(',') if x.strip()])

    feats = os.path.join(ROOT, a.features) if not os.path.isabs(a.features) else a.features
    out = os.path.join(ROOT, a.out) if not os.path.isabs(a.out) else a.out
    engine_out = out + '_engine'
    os.makedirs(out, exist_ok=True)
    os.makedirs(engine_out, exist_ok=True)

    t0 = time.time()

    # 1. features
    if a.regen_features or not os.path.isdir(feats) or not os.listdir(feats):
        print(f"[1/4] Generating fresh SIFT features -> {feats}")
        os.system(f"{sys.executable} {ROOT}/scripts/generate_sift.py "
                  f"--out {feats} --nfeatures 8000 --ratio 0.80 --contrast 0.02 "
                  f"--edge 15 --min-inliers 12 --f-thresh 1.5 --max-images 51")
    else:
        print(f"[1/4] Using existing features: {feats} ({len(os.listdir(feats))} pairs)")

    # 2. robust incremental engine -> initial poses
    print(f"[2/4] Robust incremental SfM -> {engine_out}")
    for sub in ('3D_points', 'filterted_correspondences'):
        d = os.path.join(engine_out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
    run_sfm(feats, engine_out, INTRINSICS, n_images(), cfg=cfg, verbose=a.verbose)
    m_engine = compute_metrics(engine_out)
    print(f"      engine: rot_mean={m_engine['mean_rot_err_deg']} "
          f"reproj={m_engine['mean_reproj_rms_px']} npts={m_engine['n_3d_pts']}")

    # 3-4. tracks + L2 global BA -> final
    print(f"[3/4] Multi-view tracks + L2 global BA -> {out}")
    refine_with_tracks(engine_out, out, n_passes=a.track_passes,
                       loss='linear', f_scale=1.0, verbose=True)

    # 5. evaluate (metrics that need ground truth are skipped when it is absent)
    print(f"[4/4] Evaluating")
    m = compute_metrics(out)
    p = np.load(os.path.join(out, 'poses.npz'))
    R = list(p['R_set']); sk = set(int(x) for x in p['skip_cams'])

    print('\n' + '=' * 72)
    print('RESULT')
    print('=' * 72)
    print(json.dumps(m, indent=2))
    if HAS_GT:
        def rot(A, B):
            d = A @ B.T
            return float(np.degrees(np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))))
        percam = ' '.join((f'[{rot(R[j],R_GT[j]):.0f}]' if j in sk else f'{rot(R[j],R_GT[j]):.0f}')
                          for j in range(len(R)))
        print('per-cam rot err:', percam)
    print(f'elapsed: {time.time()-t0:.0f}s')

    # Append/refresh a results file
    json.dump({'metrics': m, 'config': cfg, 'features': a.features,
               'track_passes': a.track_passes},
              open(os.path.join(out, 'result.json'), 'w'), indent=2)
    print(f"\nResult saved to {out}/  (poses.npz, 3D_points/, filterted_correspondences/, result.json)")
    print(f"Visualize with:  python visualize_results.py --result {os.path.relpath(out, ROOT)}")


if __name__ == '__main__':
    main()
