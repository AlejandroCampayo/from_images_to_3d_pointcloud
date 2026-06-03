#!/usr/bin/env python3
"""Detect SIFT features and match every image pair into correspondences.

For each pair: ratio test, mutual nearest-neighbour check, and a fundamental
matrix RANSAC pass to keep only geometrically consistent inliers. Each surviving
pair is written to `<i>_<j>.txt` (i < j by image index), one match per line as
`x1 y1 x2 y2`.

    python scripts/generate_sift.py --out features/sift \\
        --nfeatures 8000 --ratio 0.80 --min-inliers 12 --f-thresh 1.5
"""
import os, sys, argparse, itertools
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMAGE_DIR as IMAGE_DIR_DEFAULT


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-dir', default=IMAGE_DIR_DEFAULT)
    ap.add_argument('--out', required=True, help='output correspondences dir')
    ap.add_argument('--nfeatures', type=int, default=4000)
    ap.add_argument('--ratio', type=float, default=0.75, help="Lowe ratio")
    ap.add_argument('--contrast', type=float, default=0.04, help='SIFT contrastThreshold')
    ap.add_argument('--edge', type=float, default=10.0, help='SIFT edgeThreshold')
    ap.add_argument('--min-inliers', type=int, default=20)
    ap.add_argument('--f-thresh', type=float, default=1.0,
                    help='findFundamentalMat RANSAC px threshold (0 disables F-verify)')
    ap.add_argument('--max-images', type=int, default=51)
    ap.add_argument('--mutual', type=int, default=1, help='1=require mutual NN, 0=skip')
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    assert 'box' not in a.out and 'boot' not in a.out, \
        "Output dir must not contain 'box'/'boot' (would trigger raw->index remap)."

    imgs = sorted(f for f in os.listdir(a.image_dir)
                  if os.path.splitext(f)[1].lower() in {'.jpg', '.jpeg', '.png'})
    imgs = imgs[:a.max_images]
    n = len(imgs)
    print(f"Images: {n}  (out -> {a.out})")
    print(f"SIFT nfeatures={a.nfeatures} contrast={a.contrast} edge={a.edge} "
          f"ratio={a.ratio} mutual={a.mutual} f_thresh={a.f_thresh} "
          f"min_inliers={a.min_inliers}")

    sift = cv2.SIFT_create(nfeatures=a.nfeatures,
                           contrastThreshold=a.contrast,
                           edgeThreshold=a.edge)

    # Detect once per image
    kps, descs = [], []
    for idx, fn in enumerate(imgs):
        img = cv2.imread(os.path.join(a.image_dir, fn), cv2.IMREAD_GRAYSCALE)
        kp, des = sift.detectAndCompute(img, None)
        kps.append(kp)
        descs.append(des)
        print(f"  [{idx:2d}] {fn}: {0 if des is None else len(kp)} kpts")
    sys.stdout.flush()

    bf = cv2.BFMatcher(cv2.NORM_L2)

    total_pairs = 0
    total_corr = 0
    per_pair_counts = []
    for i, j in itertools.combinations(range(n), 2):
        di, dj = descs[i], descs[j]
        if di is None or dj is None or len(di) < 2 or len(dj) < 2:
            continue

        # Lowe ratio test (i -> j)
        knn = bf.knnMatch(di, dj, k=2)
        good = {}
        for pair in knn:
            if len(pair) < 2:
                continue
            m, nn = pair
            if m.distance < a.ratio * nn.distance:
                good[m.queryIdx] = m.trainIdx

        if not good:
            continue

        # Mutual NN check (j -> i)
        if a.mutual:
            knn_back = bf.knnMatch(dj, di, k=2)
            back = {}
            for pair in knn_back:
                if len(pair) < 2:
                    continue
                m, nn = pair
                if m.distance < a.ratio * nn.distance:
                    back[m.queryIdx] = m.trainIdx
            good = {qi: ti for qi, ti in good.items()
                    if back.get(ti, -1) == qi}

        if len(good) < a.min_inliers:
            continue

        pts_i = np.float32([kps[i][qi].pt for qi in good])
        pts_j = np.float32([kps[j][ti].pt for ti in good.values()])

        # Geometric verification with F-RANSAC
        if a.f_thresh > 0 and len(pts_i) >= 8:
            F, mask = cv2.findFundamentalMat(pts_i, pts_j, cv2.FM_RANSAC,
                                             a.f_thresh, 0.999)
            if F is None or mask is None:
                continue
            mask = mask.ravel().astype(bool)
            pts_i, pts_j = pts_i[mask], pts_j[mask]

        if len(pts_i) < a.min_inliers:
            continue

        out = np.hstack([pts_i, pts_j])  # x1 y1 x2 y2
        np.savetxt(os.path.join(a.out, f"{i}_{j}.txt"), out, fmt='%.6f')
        total_pairs += 1
        total_corr += len(out)
        per_pair_counts.append(len(out))

    pc = np.array(per_pair_counts) if per_pair_counts else np.array([0])
    print(f"\nDONE: {total_pairs} pair files, {total_corr} total correspondences")
    print(f"  per-pair: min={pc.min()} max={pc.max()} mean={pc.mean():.1f} "
          f"median={np.median(pc):.0f}")
    # Coverage of bootstrap-critical low-index pairs
    boot = [f"0_{k}" for k in range(1, 8)]
    have = [b for b in boot if os.path.exists(os.path.join(a.out, b + '.txt'))]
    print(f"  bootstrap pairs present: {have}")


if __name__ == '__main__':
    main()
