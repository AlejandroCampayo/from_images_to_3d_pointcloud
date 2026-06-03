#!/usr/bin/env python3
"""Run a set of engine configurations and print a comparison table.

Each experiment runs the incremental engine on a feature set and reports the
same metrics as eval_metrics, sorted by mean rotation error. Useful for
reproducing the parameter choices behind run_pipeline.py.

    python run_experiments.py --features features/sift [--only NAME,NAME]
"""
import os, sys, json, time, argparse, datetime
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from pipelines.robust_sfm import run_sfm
from eval_metrics import compute_metrics
from config import INTRINSICS, IMAGE_DIR


def _n_images():
    return len(sorted(f for f in os.listdir(IMAGE_DIR)
                      if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png'}))


# Shared defaults; each experiment overrides a few keys.
BASE = dict(
    bootstrap_cam=1, max_images=25, skip_cams=[2], random_seed=7,
    ransac_iters_f=2000, ransac_thresh_f=0.002,
    pnp_iters=200, pnp_thresh_px=15.0, match_radius_px=10.0,
    ba_interval=5, ba_local_window=8, ba_loss='huber', ba_loss_bootstrap=None,
    ba_f_scale_mult=3.0, ba_f_scale_min=5.0, ba_f_scale_max=200.0,
    min_triang_angle_deg=2.0, max_pnp_matches=600, max_pnp_per_ref=50,
    max_reproj_err_px=20.0, max_pnp_median_px=12.0,
    pose_continuity_max_rot_deg=35.0,
    ba_max_iter_local=300, ba_max_iter_global=400,
)


def E(name, desc, **ov):
    c = dict(BASE); c.update(ov)
    return {'name': name, 'description': desc, 'config': c}


# These cover the engine-stage choices behind the defaults in run_pipeline.py.
# (They evaluate the incremental engine only; the final pipeline adds the track
# bundle adjustment on top.)
lazy = dict(ba_interval=8, ba_local_window=12,
            ba_max_iter_local=500, ba_max_iter_global=300)
EXPERIMENTS = [
    E('baseline',     'BA every 5 images, window 8'),
    E('lazy',         'BA every 8 images, window 12', **lazy),
    E('lazy_w16',     'lazy schedule, window 16',
      ba_interval=8, ba_local_window=16, ba_max_iter_local=500, ba_max_iter_global=300),
    E('lazy_pnp20',   'lazy schedule, looser PnP threshold (20 px)',
      pnp_thresh_px=20.0, **lazy),
    E('lazy_linear',  'lazy schedule, L2 bundle-adjustment loss',
      ba_loss='linear', **lazy),
]


def fmt_table(rows):
    rows = sorted(rows, key=lambda r: (r['metrics'].get('mean_rot_err_deg') is None,
                                       r['metrics'].get('mean_rot_err_deg') or 9999))
    cw = [22, 52, 8, 8, 8, 8, 8, 8, 10, 8, 8]
    hdr = ['name', 'description', 'rot_mean', 'rot_med', 'rot_max',
           '<10', '<20', 'reproj', 'c_err_sc', 'chf_med', 'chf_in%']
    sep = '+' + '+'.join('-' * (w + 2) for w in cw) + '+'

    def row(cells):
        return '| ' + ' | '.join(str(cells[i]).ljust(cw[i]) for i in range(len(cw))) + ' |'

    L = [sep, row(hdr), sep]
    for r in rows:
        m = r['metrics']
        def g(k, f='{:.2f}'):
            v = m.get(k)
            return f.format(v) if v is not None else '?'
        L.append(row([r['name'][:cw[0]], r['description'][:cw[1]],
                      g('mean_rot_err_deg'), g('median_rot_err_deg'), g('max_rot_err_deg'),
                      m.get('n_cams_rot_lt10', '?'), m.get('n_cams_rot_lt20', '?'),
                      g('mean_reproj_rms_px'), g('mean_c_err_scaled', '{:.3f}'),
                      g('chamfer_median'),
                      f"{100*m['chamfer_inlier_ratio']:.0f}%" if m.get('chamfer_inlier_ratio') is not None else '?']))
    L += [sep, '', f'Generated: {datetime.datetime.now().isoformat(timespec="seconds")}']
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', default='features/sift')
    ap.add_argument('--exp-root', default='runs/experiments')
    ap.add_argument('--only', default=None, help='comma list of experiment names')
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()

    feats = os.path.join(ROOT, a.features) if not os.path.isabs(a.features) else a.features
    exp_root = os.path.join(ROOT, a.exp_root)
    os.makedirs(exp_root, exist_ok=True)
    n_imgs = _n_images()
    only = set(a.only.split(',')) if a.only else None

    summary_json = os.path.join(exp_root, 'summary.json')
    rows = []
    if os.path.exists(summary_json):
        try:
            rows = [r for r in json.load(open(summary_json))
                    if r.get('metrics', {}).get('n_cams') is not None]
        except Exception:
            rows = []
    done = {r['name'] for r in rows}

    todo = [e for e in EXPERIMENTS if (only is None or e['name'] in only)]
    for i, exp in enumerate(todo):
        name = exp['name']
        if name in done and (only is None or name not in only):
            print(f"[{i+1}/{len(todo)}] SKIP {name} (done)")
            continue
        out_dir = os.path.join(exp_root, name)
        os.makedirs(out_dir, exist_ok=True)
        # fresh dirs (avoid stale cache between configs)
        for sub in ['3D_points', 'filterted_correspondences']:
            d = os.path.join(out_dir, sub)
            if os.path.isdir(d):
                for f in os.listdir(d):
                    os.remove(os.path.join(d, f))
        print(f"\n{'='*72}\n[{i+1}/{len(todo)}] {name} — {exp['description']}\n{'='*72}")
        t0 = time.time()
        try:
            res = run_sfm(feats, out_dir, INTRINSICS, n_imgs,
                          cfg=exp['config'], verbose=a.verbose)
            status = 'OK'
        except Exception as ex:
            import traceback; traceback.print_exc()
            res, status = {'error': str(ex)}, 'FAILED'
        dt = time.time() - t0
        metrics = compute_metrics(out_dir) if status == 'OK' else {'error': res.get('error')}
        print(f"  -> {status} in {dt:.0f}s   metrics: "
              f"rot_mean={metrics.get('mean_rot_err_deg')} "
              f"reproj={metrics.get('mean_reproj_rms_px')} "
              f"c_err={metrics.get('mean_c_err_scaled')} "
              f"npts={metrics.get('n_3d_pts')}")
        rows = [r for r in rows if r['name'] != name]
        rows.append({'name': name, 'description': exp['description'],
                     'config': exp['config'], 'status': status,
                     'elapsed_s': round(dt, 1), 'metrics': metrics})
        json.dump(rows, open(summary_json, 'w'), indent=2)
        open(os.path.join(exp_root, 'summary.txt'), 'w').write(fmt_table(rows))

    print('\n' + fmt_table(rows))
    print(f"Summary: {os.path.join(exp_root, 'summary.txt')}")


if __name__ == '__main__':
    main()
