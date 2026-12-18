# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Global joint refinement of per-image survey placements.

The hybrid survey registration (prior_coverage_opencv._register_site) places
every image with a pixel -> reference (local ENU metres) transform built from
a per-camera spanning-tree chain, one rig-constant cross-camera transform and
piecewise GPS anchoring. Each frame is therefore tied to its neighbours by at
most ONE measured link, side cameras are placed through the CENTER chain, and
ground seen again on a later pass is related to the first pass by GPS alone.

This module treats that placement as an initial guess and re-solves ALL
placements together:

  1. Candidate image pairs are read off the initial footprints: sequential
     neighbours (i+-1, i+-2), cross-camera pairs at the same / adjacent
     trigger, and "loop" pairs - any two images far apart in time (or on
     different flight lines / passes / cameras) whose footprints overlap.
  2. Each pair is matched on cached SIFT features. The initial placement
     predicts where every keypoint should land, so matches are gated by a
     translation vote around that prediction before the RANSAC affine. That
     prior rejects the repetitive-water false matches that defeat unguided
     matching, and recovers low-overlap pairs.
  3. One sparse linear least-squares problem solves a 6-dof affine per image
     so that matched points from different images land on the same ground
     point, with weak priors holding the solution to the initial (GPS)
     placement. Robust reweighting (graduated Cauchy) discards false edges.

The measured correspondences also give an objective accuracy figure: the
distance, in pixels, between where two images put the same ground point,
before and after refinement, per pair class, optionally on held-out pairs.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from viame import image_kernels
from viame.image_processing import features, matching
from viame.utilities import geometry

_PIX_NORM = 1000.0      # pixel normalisation for conditioning


class RefineOptions:
    """Tunables for :func:`refine_placements`."""

    def __init__(self, **kw):
        # features
        self.scale = 0.5                # image scale for SIFT
        self.nfeatures = 8192
        self.sift_contrast = 0.04
        self.threads = 8
        self.use_gpu = True             # torch/CUDA descriptor matching
        # Source of correspondences: 'sift', 'aliked_lightglue' (learned
        # keypoints and matcher, see registration_learned) or
        # 'sift+aliked_lightglue' (both pooled).  The learned matcher needs
        # the lightglue package; without it SIFT is used.
        self.matcher = 'sift'
        self.learned_scale = 0.25       # image scale for the learned features
        self.learned_keypoints = 4096
        # candidate pairs
        self.seq_span = 2               # same camera, index distance
        self.seq_min_overlap = 0.10
        self.xcam_span = 1              # other camera, trigger distance
        self.xcam_min_overlap = 0.03
        self.loop_min_gap = 6           # trigger distance for a revisit pair
        self.loop_min_overlap = 0.15
        self.loop_per_frame = 6
        self.footprint_pad_m = 6.0      # tolerance for initial-placement error
        # Repeat passes can be placed tens of metres apart by the initial
        # (GPS) placement, so revisit candidates and their matching use a much
        # wider tolerance than same-pass pairs; a second round then re-reads
        # the candidates off the refined placement.
        self.loop_pad_m = 60.0
        self.rounds = 2
        # matching
        self.match_ratio = 0.80
        self.prior_radius_px = 1500.0   # max deviation from the prediction
        self.vote_bin_px = 40.0
        self.vote_radius_px = 140.0
        self.ransac_px = 5.0
        self.min_inliers = 14
        self.max_aniso = 1.6
        self.loop_prior_radius_px = 7000.0
        self.loop_vote_bin_px = 80.0
        self.loop_vote_radius_px = 300.0
        self.loop_min_inliers = 25
        self.loop_max_aniso = 1.3
        self.scale_range = (0.6, 1.6)
        self.min_spread_px = 60.0
        self.keep_per_edge = 48
        # solver
        self.sigma_px = 2.0             # correspondence noise
        self.sigma_pos_m = 4.0          # absolute position prior (GPS)
        self.sigma_shape_m = 3.0        # prior on scale/rotation at half-diag
        self.sigma_smooth_m = 2.5       # consecutive-frame correction smoothness
        self.sigma_rig_m = 2.5          # same-trigger cross-camera rigidity
        self.solve_tilt = True          # per-camera tilt (projective) term
        self.sigma_tilt = 0.05          # weak zero prior on the tilt vector
        # The tilt is one shared parameter per camera, so it is only solved
        # once the kernel is this narrow: while repeat passes are still far
        # apart, their residuals would otherwise be absorbed into it.
        self.tilt_from_px = 250.0
        # One radial lens distortion term per camera, x -> x (1 + k |x|^2) on
        # normalised pixels, solved with the tilt.  Off by default.  A
        # homography cannot carry it, so the placements written out do not
        # include it: it only keeps the distortion from leaking into the
        # placements, and is reported (pixels at the image corner).
        self.solve_distortion = False
        self.sigma_distortion = 0.05
        # Graduated robust kernel width (px); 0 = plain least squares. It
        # starts far wider than any plausible initial error - repeat passes
        # can start thousands of pixels apart - and narrows only as the
        # solution converges, so true pairs are pulled in before the kernel
        # is tight enough to discard them.
        self.robust_schedule_px = (0.0, 0.0, 0.0, 3000.0, 1500.0, 600.0, 250.0,
                                   100.0, 50.0, 25.0, 12.0, 6.0, 4.0, 4.0)
        self.edge_reject_px = 25.0
        # terrain height: per-frame grids of parallax per unit baseline,
        # measured from the matches and fed back into the solve
        self.solve_height = True
        self.height_rounds = 2
        self.height_cell_px = 216        # grid cell, full-resolution pixels
        self.height_perp_m = 0.25        # a match must lie this close to its epipolar line
        self.height_range = (-0.4, 0.8)  # h / (H - h) accepted
        self.height_min_baseline_m = 8.0
        self.height_min_samples = 5      # per grid cell
        # frames the solve leaves stranded are re-placed through their best
        # match and the solve repeated, this many times at most
        self.reseat_rounds = 3
        # frames without any image link follow their linked neighbours
        self.carry_to_unlinked = True
        self.carry_max_gap = 12          # triggers; a longer gap ends a pass
        # evaluation
        self.holdout_frac = 0.0
        self.seed = 0
        self.verbose = True
        for k, v in kw.items():
            if not hasattr(self, k):
                raise TypeError('unknown refine option %r' % k)
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _affine_of(T, w, h):
    """2x3 affine best approximating the 3x3 transform T over the image."""
    T = np.asarray(T, np.float64)
    xs = np.array([0.0, w / 2.0, w])
    ys = np.array([0.0, h / 2.0, h])
    P = np.array([[x, y, 1.0] for y in ys for x in xs])
    Q = P @ T.T
    Q = Q[:, :2] / Q[:, 2:3]
    X, *_ = np.linalg.lstsq(P, Q, rcond=None)
    return X.T                                  # 2x3


def _apply(A, pts):
    return pts @ A[:, :2].T + A[:, 2]


def _corners(w, h):
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)


def _signed_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _clip_convex(subject, clip):
    """Sutherland-Hodgman: clip polygon `subject` by convex `clip` (CCW)."""
    out = [tuple(p) for p in subject]
    n = len(clip)
    for k in range(n):
        a, b = clip[k], clip[(k + 1) % n]
        ex, ey = b[0] - a[0], b[1] - a[1]
        inp, out = out, []
        if not inp:
            break
        s = inp[-1]
        ds = ex * (s[1] - a[1]) - ey * (s[0] - a[0])
        for e in inp:
            de = ex * (e[1] - a[1]) - ey * (e[0] - a[0])
            if de >= 0:
                if ds < 0:
                    t = ds / (ds - de)
                    out.append((s[0] + t * (e[0] - s[0]),
                                s[1] + t * (e[1] - s[1])))
                out.append(e)
            elif ds >= 0:
                t = ds / (ds - de)
                out.append((s[0] + t * (e[0] - s[0]),
                            s[1] + t * (e[1] - s[1])))
            s, ds = e, de
    return np.array(out, np.float64) if len(out) >= 3 else None


def _overlap_frac(pa, pb):
    """Intersection area over the smaller polygon's area (convex quads)."""
    aa, ab = _signed_area(pa), _signed_area(pb)
    if abs(aa) < 1e-9 or abs(ab) < 1e-9:
        return 0.0
    if aa < 0:
        pa = pa[::-1]
    if ab < 0:
        pb = pb[::-1]
    inter = _clip_convex(pa, pb)
    if inter is None:
        return 0.0
    return abs(_signed_area(inter)) / min(abs(aa), abs(ab))


def _grow(poly, pad):
    """Push polygon vertices `pad` units away from the centroid."""
    c = poly.mean(0)
    d = poly - c
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return poly + d / np.maximum(n, 1e-9) * pad


# ---------------------------------------------------------------------------
# candidate pairs
# ---------------------------------------------------------------------------

def _candidate_pairs(frames, A0, opts, loop_pad=None):
    """Return [(i, j, cls, overlap)] with i < j, from initial footprints."""
    n = len(frames)
    loop_pad = opts.loop_pad_m if loop_pad is None else loop_pad
    fp, fpl, ctr, rad = {}, {}, np.full((n, 2), np.nan), np.zeros(n)
    for k, f in enumerate(frames):
        if A0[k] is None:
            continue
        raw = _apply(A0[k], _corners(f['width'], f['height']))
        fp[k] = _grow(raw, opts.footprint_pad_m)
        q = fpl[k] = _grow(raw, max(loop_pad, opts.footprint_pad_m))
        ctr[k] = q.mean(0)
        rad[k] = np.max(np.linalg.norm(q - ctr[k], axis=1))

    # index of each frame within its camera, and trigger rank across cameras
    trig = sorted({f['timestep'] for f in frames})
    trank = {t: r for r, t in enumerate(trig)}
    by_cam = {}
    for k, f in enumerate(frames):
        by_cam.setdefault(f['cam'], []).append(k)
    cidx = {}
    for cam, ks in by_cam.items():
        ks.sort(key=lambda k: frames[k]['timestep'])
        for r, k in enumerate(ks):
            cidx[k] = r

    def usable(k):
        f = frames[k]
        return not f.get('is_water') or f.get('label') == 'coastal'

    valid = [k for k in range(n) if k in fp]
    pairs, loops = [], {}
    if not valid:
        return pairs
    V = np.array(valid)
    D = np.linalg.norm(ctr[V][:, None, :] - ctr[V][None, :, :], axis=2)
    near = D < (rad[V][:, None] + rad[V][None, :])
    ii, jj = np.nonzero(np.triu(near, 1))
    for a, b in zip(V[ii], V[jj]):
        i, j = int(a), int(b)
        if not (usable(i) and usable(j)):
            continue
        fi, fj = frames[i], frames[j]
        dt = abs(trank[fi['timestep']] - trank[fj['timestep']])
        same = fi['cam'] == fj['cam']
        if same and abs(cidx[i] - cidx[j]) <= opts.seq_span:
            cls, thr = 'seq', opts.seq_min_overlap
        elif not same and dt <= opts.xcam_span:
            cls, thr = 'xcam', opts.xcam_min_overlap
        elif dt >= opts.loop_min_gap:
            cls, thr = 'loop', opts.loop_min_overlap
        else:
            continue
        src = fpl if cls == 'loop' else fp
        ov = _overlap_frac(src[i], src[j])
        if ov < thr:
            continue
        if cls == 'loop':
            loops.setdefault(i, []).append((ov, j))
            loops.setdefault(j, []).append((ov, i))
        else:
            pairs.append((i, j, cls, ov))

    # Loop pairs: per frame, the best-overlapping partners, spread over
    # distinct revisits (not several consecutive frames of the same pass).
    chosen = {}
    for i, cands in loops.items():
        picked = []
        for ov, j in sorted(cands, reverse=True):
            tj = trank[frames[j]['timestep']]
            if any(frames[p]['cam'] == frames[j]['cam'] and
                   abs(trank[frames[p]['timestep']] - tj) <= 2
                   for p in picked):
                continue
            picked.append(j)
            chosen[(min(i, j), max(i, j))] = ov
            if len(picked) >= opts.loop_per_frame:
                break
    pairs.extend((i, j, 'loop', ov) for (i, j), ov in chosen.items())
    return pairs


# ---------------------------------------------------------------------------
# features and matching
# ---------------------------------------------------------------------------

def _read_gray(path, scale):
    """(grayscale image at `scale`, x and y factors back to full-size pixels),
    or None when the image cannot be read.

    At half scale a JPEG is decoded at half size directly (several times
    faster), as `cv2.IMREAD_REDUCED_GRAYSCALE_2` did; other images and scales
    are read whole and area-averaged down.
    """
    from PIL import Image
    try:
        with Image.open(str(path)) as image:
            w, h = image.size
            if abs(scale - 0.5) < 1e-6 and image.format == 'JPEG':
                image.draft('L', (w // 2, h // 2))
                gray = np.array(image.convert('L'))
                if gray.shape[1] * 2 <= w + 1:
                    return gray, w / float(gray.shape[1]), h / float(gray.shape[0])
            full = np.array(image.convert('L'))
    except OSError:
        return None
    gray = image_kernels.resize_area(full, int(w * scale), int(h * scale))
    return gray, w / float(gray.shape[1]), h / float(gray.shape[0])


class _FeatureStore:
    """SIFT keypoints/descriptors per image, extracted once."""

    def __init__(self, paths, opts):
        self.paths = paths
        self.opts = opts
        self.feats = {}

    def _extract(self, k):
        o = self.opts
        gray = _read_gray(self.paths[k], o.scale)
        if gray is None:
            return None
        gray, sx, sy = gray
        if gray.std() < 20:
            gray = image_kernels.clahe(np.ascontiguousarray(gray), 4.0, 8, 8)
        kp, des = features.sift(np.ascontiguousarray(gray),
                                n_features=o.nfeatures,
                                contrast_threshold=o.sift_contrast)
        if des is None or len(kp) < 8:
            return None
        pts = np.array(kp[:, :2], np.float32)
        pts[:, 0] *= sx
        pts[:, 1] *= sy
        return pts, np.clip(np.rint(des), 0, 255).astype(np.uint8)

    def prefetch(self, keys, progress=None):
        keys = [k for k in keys if k not in self.feats]
        if not keys:
            return
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.opts.threads) as ex:
            for n, (k, f) in enumerate(zip(keys, ex.map(self._extract, keys))):
                self.feats[k] = f
                if progress and (n + 1) % 100 == 0:
                    progress('features %d/%d [%.0f s]'
                             % (n + 1, len(keys), time.time() - t0))

    def get(self, k):
        if k not in self.feats:
            self.feats[k] = self._extract(k)
        return self.feats[k]


class _Matcher:
    """2-nearest-neighbour descriptor matching, on the GPU when available."""

    def __init__(self, use_gpu=True):
        self.torch = None
        if use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
            except Exception:
                self.torch = None
        self._gpu_cache = {}
        self._gpu_failures = 0

    def _gpu(self, key, des):
        t = self._gpu_cache.get(key)
        if t is None:
            if len(self._gpu_cache) > 256:
                self._gpu_cache.clear()
            t = self.torch.from_numpy(des).cuda().float()
            self._gpu_cache[key] = t
        return t

    def knn2(self, key_a, des_a, key_b, des_b):
        """(index of best, best distance, second distance) per row of a."""
        if self.torch is not None:
            try:
                torch = self.torch
                a, b = self._gpu(key_a, des_a), self._gpu(key_b, des_b)
                d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] \
                    - 2.0 * a @ b.T
                v, ix = torch.topk(d2, 2, dim=1, largest=False)
                v = v.clamp_min(0).sqrt().cpu().numpy()
                return ix[:, 0].cpu().numpy(), v[:, 0], v[:, 1]
            except RuntimeError:
                # e.g. out of GPU memory, which another process or the
                # detectors of this pipeline may only hold for a while: free
                # what is cached and match this pair on the CPU, and give up
                # on the GPU only after repeated failures.
                self._gpu_cache.clear()
                self._gpu_failures += 1
                try:
                    self.torch.cuda.empty_cache()
                except Exception:
                    pass
                if self._gpu_failures >= 20:
                    self.torch = None
        # Exhaustive 2-NN in rooted L2, as cv2.BFMatcher(NORM_L2) reports it
        idx, dist = matching.nearest(des_a.astype(np.float32),
                                     des_b.astype(np.float32), 2, False,
                                     with_distance=True)
        idx, dist = np.asarray(idx), np.asarray(dist, np.float64)
        ix = idx[:, 0]
        d1 = dist[:, 0]
        d2 = dist[:, 1] if dist.shape[1] > 1 else np.full(len(d1), np.inf)
        return ix, d1, d2


class _Correspondences:
    """Putative matches of an image pair from the enabled sources: SIFT with
    a ratio test, and/or learned matches."""

    def __init__(self, store, matcher, opts, learned=None, use_sift=True):
        self.store, self.matcher, self.opts = store, matcher, opts
        self.learned, self.use_sift = learned, use_sift

    def prefetch(self, keys, progress=None):
        if self.use_sift:
            self.store.prefetch(keys, progress)
        if self.learned is not None:
            t0 = time.time()
            todo = [k for k in keys if k not in self.learned.feats]
            for n, k in enumerate(todo):
                self.learned.get(k)
                if progress and (n + 1) % 100 == 0:
                    progress('learned features %d/%d [%.0f s]'
                             % (n + 1, len(todo), time.time() - t0))

    def putative(self, i, j):
        """(pts_i, pts_j) float64 Nx2 in full-resolution pixels, or None."""
        ps, qs = [], []
        if self.use_sift:
            fa, fb = self.store.get(i), self.store.get(j)
            if fa is not None and fb is not None and len(fb[0]) >= 3:
                ix, d1, d2 = self.matcher.knn2(i, fa[1], j, fb[1])
                good = d1 < self.opts.match_ratio * d2
                ps.append(fa[0][good].astype(np.float64))
                qs.append(fb[0][ix[good]].astype(np.float64))
        if self.learned is not None:
            m = self.learned.match(i, j)
            if m is not None:
                ps.append(m[0])
                qs.append(m[1])
        if not ps:
            return None
        return np.vstack(ps), np.vstack(qs)


def _match_pair(pq, P_ab, opts, wide=False):
    """Verify the putative matches `pq` of image a to image b.

    P_ab is the 2x3 affine predicting a-pixels in b-pixels from the initial
    placement. Returns (pts_a, pts_b, n_inliers) or None.
    """
    if pq is None:
        return None
    p, q = pq
    if wide:
        radius, vbin, vrad = (opts.loop_prior_radius_px, opts.loop_vote_bin_px,
                              opts.loop_vote_radius_px)
        min_inl, max_aniso = opts.loop_min_inliers, opts.loop_max_aniso
    else:
        radius, vbin, vrad = (opts.prior_radius_px, opts.vote_bin_px,
                              opts.vote_radius_px)
        min_inl, max_aniso = opts.min_inliers, opts.max_aniso
    if len(p) < min_inl:
        return None
    d = q - _apply(P_ab, p)
    ok = np.linalg.norm(d, axis=1) <= radius
    if ok.sum() < min_inl:
        return None
    p, q, d = p[ok], q[ok], d[ok]

    # Translation vote around the prediction: true matches agree on one
    # offset (to within rotation/scale error of the prior), water matches
    # scatter over the whole search disc.
    b = vbin
    nb = int(np.ceil(2 * radius / b)) + 1
    gx = np.clip(((d[:, 0] + radius) / b).astype(int), 0, nb - 1)
    gy = np.clip(((d[:, 1] + radius) / b).astype(int), 0, nb - 1)
    hist = np.zeros((nb, nb), np.float32)
    np.add.at(hist, (gy, gx), 1.0)
    # 3x3 neighbourhood sum, zero outside the histogram
    hist = image_kernels.box_blur(hist, 3, border='constant') * 9.0
    py, px = np.unravel_index(int(np.argmax(hist)), hist.shape)
    peak = np.array([(px + 0.5) * b - radius,
                     (py + 0.5) * b - radius])
    sel = np.linalg.norm(d - peak, axis=1) <= vrad
    if sel.sum() < min_inl:
        return None
    peak = np.median(d[sel], axis=0)
    sel = np.linalg.norm(d - peak, axis=1) <= vrad
    if sel.sum() < min_inl:
        return None
    p, q = p[sel], q[sel]

    M, mask = geometry.estimate_affine_2d(
        p.astype(np.float32), q.astype(np.float32), threshold=opts.ransac_px,
        confidence=0.999, max_iterations=2000)
    if M is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    if inl.sum() < min_inl:
        return None
    sv = np.linalg.svd(M[:, :2], compute_uv=False)
    if sv[1] <= 1e-9 or sv[0] / sv[1] > max_aniso:
        return None
    s = float(np.sqrt(sv[0] * sv[1]))
    if not (opts.scale_range[0] <= s <= opts.scale_range[1]):
        return None
    p, q = p[inl], q[inl]
    # collinear / single-clump inliers give an unconstrained transform
    ev = np.linalg.eigvalsh(np.cov(p.T))
    if ev[0] <= 0 or np.sqrt(ev[0]) < opts.min_spread_px:
        return None

    n_inl = len(p)
    if n_inl > opts.keep_per_edge:
        # keep a spatially spread subset: round-robin over a coarse grid
        lo, hi = p.min(0), p.max(0)
        g = np.minimum(((p - lo) / np.maximum(hi - lo, 1e-6) * 6).astype(int),
                       5)
        cell = g[:, 0] * 6 + g[:, 1]
        order = np.argsort(cell, kind='stable')
        rank = np.zeros(n_inl, int)
        _, start, counts = np.unique(cell[order], return_index=True,
                                     return_counts=True)
        for s0, c in zip(start, counts):
            rank[order[s0:s0 + c]] = np.arange(c)
        keep = np.argsort(rank, kind='stable')[:opts.keep_per_edge]
        p, q = p[keep], q[keep]
    return p, q, n_inl


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------

def _norm_pts(pts, w, h):
    """Pixels -> centred, normalised homogeneous rows [u, v, 1]."""
    out = np.ones((len(pts), 3))
    out[:, 0] = (pts[:, 0] - w / 2.0) / _PIX_NORM
    out[:, 1] = (pts[:, 1] - h / 2.0) / _PIX_NORM
    return out


def _to_norm(A, w, h):
    """2x3 affine on raw pixels -> 2x3 on normalised centred pixels."""
    B = np.empty((2, 3))
    B[:, :2] = A[:, :2] * _PIX_NORM
    B[:, 2] = A[:, :2] @ np.array([w / 2.0, h / 2.0]) + A[:, 2]
    return B


def _from_norm(B, w, h):
    A = np.empty((2, 3))
    A[:, :2] = B[:, :2] / _PIX_NORM
    A[:, 2] = B[:, 2] - A[:, :2] @ np.array([w / 2.0, h / 2.0])
    return A


def _h(B):
    return np.vstack([B, [0.0, 0.0, 1.0]])


def _rect(X, g):
    """Tilt rectification of normalised pixel coordinates (n x 2).

    A camera that is not pointing straight down sees the ground through a
    projective map, x_ground ~ A x / (1 + g.x): g is the direction and size
    of the tilt (|g| = tan(tilt) / focal length). Dividing by (1 + g.x) once
    per camera leaves a plain affine per image.

    A third element of g, when present, is a radial lens distortion term
    applied first: x -> x (1 + k |x|^2).
    """
    if len(g) > 2 and g[2] != 0.0:
        X = X * (1.0 + g[2] * (X * X).sum(1))[:, None]
    return X / (1.0 + X @ g[:2])[:, None]


def _edge_residuals_px(sol, e, frames):
    """Pixel distance, in image j, between each point matched in image j and
    where image i's placement puts the same ground point."""
    B, G = sol
    u = _rect(e['U'][:, :2], G[frames[e['i']]['cam']])
    v = _rect(e['V'][:, :2], G[frames[e['j']]['cam']])
    M = np.linalg.inv(_h(B[e['j']])) @ _h(B[e['i']])
    return np.linalg.norm(u @ M[:2, :2].T + M[:2, 2] - v, axis=1) * _PIX_NORM


def _solve(frames, B0, edges, opts, px_per_unit, init=None):
    """Joint robust Gauss-Newton solve.

    B0: {k: 2x3 initial affine, normalised pixels -> reference}. edges: dicts
    with i, j, U (n x 3), V (n x 3), train. Returns (B, G): B {k: 2x3 refined
    affine on tilt-rectified normalised pixels}, G {camera: tilt 2-vector}.

    The correspondence residual is measured in IMAGE pixels,
        r = B_j^-1 (B_i u) - v,     u, v tilt-rectified,
    not on the ground: a ground-space residual is homogeneous in the
    unknowns, so least squares shrinks the whole map to reduce it. Each
    iteration solves for a small right-multiplied affine update D_k per frame
    (B_k <- B_k (I + D_k)) and an additive update of each camera's tilt.

    The tilt term matters: for a camera pitched or canted by a few degrees,
    consecutive frames are related by an affine with a slight stretch along
    the tilt direction (0.5% per frame for 2.5 degrees here). Per-image
    affines can only reproduce that by growing in scale frame after frame, so
    a chain of them drifts to a multiple of the true footprint size. With the
    tilt solved once per camera the per-image scale stays constant.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl

    keys = sorted(B0)
    col = {k: 6 * c for c, k in enumerate(keys)}
    cams = sorted({frames[k]['cam'] for k in keys}, key=str)
    solve_dist = bool(getattr(opts, 'solve_distortion', False))
    ng = 3 if solve_dist else 2              # per-camera unknowns
    gcol = {c: 6 * len(keys) + ng * n for n, c in enumerate(cams)}
    ncol = 6 * len(keys) + ng * len(cams)
    if init is None:
        B = {k: B0[k].copy() for k in keys}
        G = {c: np.zeros(ng) for c in cams}
    else:
        B = {k: init[0][k].copy() for k in keys}
        G = {c: np.resize(init[1][c], ng) if len(init[1][c]) >= ng
             else np.r_[init[1][c], np.zeros(ng - len(init[1][c]))]
             for c in cams}
    train = [e for e in edges if e['train']]
    w_corr = _PIX_NORM / opts.sigma_px
    solve_tilt = bool(opts.solve_tilt)

    by_cam, by_trig = {}, {}
    for k in keys:
        by_cam.setdefault(frames[k]['cam'], []).append(k)
        by_trig.setdefault(frames[k]['timestep'], []).append(k)
    trank = {t: n for n, t in enumerate(sorted(by_trig))}
    links = []                              # (a, b, sigma): keep centre offset
    for ks in by_cam.values():
        ks.sort(key=lambda k: frames[k]['timestep'])
        for a, b in zip(ks[:-1], ks[1:]):
            gap = trank[frames[b]['timestep']] - trank[frames[a]['timestep']]
            if gap <= 3:
                links.append((a, b, opts.sigma_smooth_m * np.sqrt(gap)))
    for ks in by_trig.values():
        for n, a in enumerate(ks):
            for b in ks[n + 1:]:
                links.append((a, b, opts.sigma_rig_m))
    half = {k: 0.5 * np.hypot(frames[k]['width'], frames[k]['height'])
            / _PIX_NORM for k in keys}

    # Shape prior target: the initial orientation at the camera's typical
    # scale. A chain-built initial placement can carry the scale drift
    # described above, so its per-frame scale is not trusted.
    L0 = {}
    for c, ks in by_cam.items():
        sc = float(np.median([np.sqrt(abs(np.linalg.det(B0[k][:, :2])))
                              for k in ks]))
        for k in ks:
            U_, _, Vt = np.linalg.svd(B0[k][:, :2])
            L0[k] = sc * (U_ @ Vt)

    # B0 is always the prior; `init` (a previous round's solution) is only
    # the starting point, and then needs no unweighted warm-up steps.
    schedule = [d for d in opts.robust_schedule_px if init is None or d > 0]
    debug = bool(os.environ.get('VIAME_REFINE_DEBUG'))
    if debug:
        print('      solve: %d training pairs' % len(train))
    for delta in schedule:
        R, C, V, rhs, wts = [], [], [], [], []
        nrow = 0
        med = {}
        tilt_on = solve_tilt and 0 < delta <= opts.tilt_from_px

        # ---- correspondences (pixel residuals) ----
        for e in train:
            i, j = e['i'], e['j']
            ci_, cj_ = frames[i]['cam'], frames[j]['cam']
            M = np.linalg.inv(_h(B[j])) @ _h(B[i])
            U = _rect(e['U'][:, :2], G[ci_])
            Vr = _rect(e['V'][:, :2], G[cj_])
            pred = U @ M[:2, :2].T + M[:2, 2]        # n x 2
            r0 = pred - Vr
            n = len(U)
            rn = np.linalg.norm(r0, axis=1) * _PIX_NORM
            if debug:
                med.setdefault(e['cls'], []).append(float(np.median(rn)))
            w = np.full(n, w_corr)
            if delta > 0:
                w = w / np.sqrt(1.0 + (rn / delta) ** 2)
                if np.median(rn) > max(opts.edge_reject_px, 2.0 * delta):
                    w = w * 1e-3
            ci, cj = col[i], col[j]
            rows = nrow + np.arange(2 * n).reshape(n, 2)
            one = np.ones(n)
            MU = U @ M[:2, :2].T                     # M_lin u
            if solve_dist:
                x0, y0 = e['U'][:, :2], e['V'][:, :2]
                dU = x0 * (x0 * x0).sum(1)[:, None]
                dV = y0 * (y0 * y0).sum(1)[:, None]
            for a in range(2):                       # residual component
                ra = rows[:, a]
                # d r_a / d D_i : M_lin[a, b] * [u, v, 1] on row b of D_i
                for b in range(2):
                    for c, val in enumerate((U[:, 0], U[:, 1], one)):
                        R.append(ra)
                        C.append(np.full(n, ci + 3 * b + c))
                        V.append(M[a, b] * val)
                # d r_a / d D_j : -[pu, pv, 1] on row a of D_j
                for c, val in enumerate((pred[:, 0], pred[:, 1], one)):
                    R.append(ra)
                    C.append(np.full(n, cj + 3 * a + c))
                    V.append(-val)
                if tilt_on:
                    # du/dg = -u u^T  ->  d r / d g_i = -(M_lin u) u^T,
                    #                     d r / d g_j = +v v^T
                    for m in range(2):
                        R.append(ra)
                        C.append(np.full(n, gcol[ci_] + m))
                        V.append(-MU[:, a] * U[:, m])
                        R.append(ra)
                        C.append(np.full(n, gcol[cj_] + m))
                        V.append(Vr[:, a] * Vr[:, m])
                    if solve_dist:
                        # du/dk ~ x |x|^2 (the tilt denominator is near 1)
                        #   d r / d k_i = M_lin (x |x|^2),  d r / d k_j = -(...)
                        R.append(ra)
                        C.append(np.full(n, gcol[ci_] + 2))
                        V.append(dU @ M[a, :2])
                        R.append(ra)
                        C.append(np.full(n, gcol[cj_] + 2))
                        V.append(-dV[:, a])
            rhs.append((-r0).ravel())
            wts.append(np.repeat(w, 2))
            nrow += 2 * n

        # ---- priors (reference units) ----
        pr_R, pr_C, pr_V, pr_rhs, pr_w = [], [], [], [], []
        npr = 0

        def prior(entries, b, w):
            nonlocal npr
            for c, v in entries:
                pr_R.append(npr)
                pr_C.append(c)
                pr_V.append(v)
            pr_rhs.append(b)
            pr_w.append(w)
            npr += 1

        for k in keys:
            c = col[k]
            L = B[k][:, :2]
            for a in range(2):
                # centre: c_k + L [d13, d23] = c0
                prior([(c + 2, L[a, 0]), (c + 5, L[a, 1])],
                      B0[k][a, 2] - B[k][a, 2], 1.0 / opts.sigma_pos_m)
                # linear part, column m: L[:, m] + L [d1m, d2m] = L0[:, m]
                for m in range(2):
                    prior([(c + m, half[k] * L[a, 0]),
                           (c + 3 + m, half[k] * L[a, 1])],
                          half[k] * (L0[k][a, m] - B[k][a, m]),
                          1.0 / opts.sigma_shape_m)
        for a_, b_, sig in links:
            ca, cb = col[a_], col[b_]
            La, Lb = B[a_][:, :2], B[b_][:, :2]
            for a in range(2):
                prior([(ca + 2, La[a, 0]), (ca + 5, La[a, 1]),
                       (cb + 2, -Lb[a, 0]), (cb + 5, -Lb[a, 1])],
                      (B0[a_][a, 2] - B0[b_][a, 2])
                      - (B[a_][a, 2] - B[b_][a, 2]), 1.0 / sig)
        pr_rhs = np.array(pr_rhs)
        pr_w = np.array(pr_w)
        if delta > 0:                                # Huber on the priors
            z = np.abs(pr_rhs) * pr_w
            pr_w = pr_w * np.where(z > 2.0, 2.0 / np.maximum(z, 1e-12), 1.0)
        # tilt: weak pull to zero (or pinned there when not solved), so a
        # camera with no informative pairs stays untilted
        n_geo = npr
        wg = (1.0 / opts.sigma_tilt) if tilt_on else 1e6
        tilt_R, tilt_C, tilt_V, tilt_rhs = [], [], [], []
        for c in cams:
            for m in range(2):
                tilt_R.append(len(tilt_rhs))
                tilt_C.append(gcol[c] + m)
                tilt_V.append(1.0)
                # solved: pull the tilt itself to zero; held: zero update
                tilt_rhs.append(-G[c][m] if tilt_on else 0.0)
        # distortion: its own weak pull to zero, on separate rows so that
        # the tilt weight above is unchanged
        dist_R, dist_C, dist_rhs = [], [], []
        if solve_dist:
            for c in cams:
                dist_R.append(len(dist_rhs))
                dist_C.append(gcol[c] + 2)
                dist_rhs.append(-G[c][2] if tilt_on else 0.0)

        if R:
            Jc = sp.csr_matrix(
                (np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                shape=(nrow, ncol))
            rc = np.concatenate(rhs)
            wc = np.concatenate(wts)
            Jc = sp.diags(wc) @ Jc
            N = Jc.T @ Jc
            g = Jc.T @ (rc * wc)
        else:
            N = sp.csr_matrix((ncol, ncol))
            g = np.zeros(ncol)
        Jp = sp.csr_matrix((pr_V, (pr_R, pr_C)), shape=(n_geo, ncol))
        Jp = sp.diags(pr_w) @ Jp
        Jt = sp.csr_matrix((tilt_V, (tilt_R, tilt_C)),
                           shape=(len(tilt_rhs), ncol)) * wg
        N = (N + Jp.T @ Jp + Jt.T @ Jt).tocsc()
        g = g + Jp.T @ (pr_rhs * pr_w) + Jt.T @ (np.array(tilt_rhs) * wg)
        if solve_dist:
            wd = (1.0 / opts.sigma_distortion) if tilt_on else 1e6
            Jd = sp.csr_matrix((np.ones(len(dist_rhs)), (dist_R, dist_C)),
                               shape=(len(dist_rhs), ncol)) * wd
            N = (N + Jd.T @ Jd).tocsc()
            g = g + Jd.T @ (np.array(dist_rhs) * wd)
        N = N + sp.identity(ncol, format='csc') * 1e-6
        d = spl.splu(N).solve(g)
        if debug:
            print('      delta %6.0f  ' % delta + '  '.join(
                '%s med %.1f max %.0f' % (c, np.median(v), np.max(v))
                for c, v in sorted(med.items())) + '  tilt ' + ' '.join(
                '%s(%.4f,%.4f)' % (c, G[c][0], G[c][1]) for c in cams))
        for k in keys:
            D = np.eye(3)
            D[:2] += d[col[k]:col[k] + 6].reshape(2, 3)
            B[k] = (_h(B[k]) @ D)[:2]
        for c in cams:
            G[c] = G[c] + d[gcol[c]:gcol[c] + ng]
    return B, G


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------

def _summarise(edges, sol, frames, train):
    out = {}
    for cls in ('seq', 'xcam', 'loop'):
        med = [float(np.median(_edge_residuals_px(sol, e, frames)))
               for e in edges if e['cls'] == cls and e['train'] == train]
        if med:
            med = np.array(med)
            out[cls] = {'edges': int(len(med)),
                        'median_px': float(np.median(med)),
                        'p90_px': float(np.percentile(med, 90)),
                        'max_px': float(med.max())}
    return out


def format_report(report):
    lines = []
    c = report['candidates']
    m = report['matched']
    lines.append('pairs matched / candidate:  ' + ', '.join(
        '%s %d/%d' % (k, m.get(k, 0), c.get(k, 0))
        for k in ('seq', 'xcam', 'loop')))
    for tag in ('train', 'holdout'):
        b, a = report['before'][tag], report['after'][tag]
        for cls in ('seq', 'xcam', 'loop'):
            if cls not in b:
                continue
            lines.append(
                '%-7s %-4s %4d edges  median %7.1f -> %5.1f px   '
                'p90 %7.1f -> %5.1f px'
                % (tag, cls, b[cls]['edges'], b[cls]['median_px'],
                   a[cls]['median_px'], b[cls]['p90_px'], a[cls]['p90_px']))
    lines.append('edges rejected as outliers: %d; frames with a measured '
                 'edge: %d/%d' % (report['rejected_edges'],
                                  report['frames_with_edges'],
                                  report['frames']))
    if report.get('distortion_corner_px'):
        lines.append('lens distortion (px at the image corner): ' + ', '.join(
            '%s %+.1f' % kv
            for kv in sorted(report['distortion_corner_px'].items())))
    if report.get('tilt_per_kpx'):
        lines.append('camera tilt (scale change per 1000 px, x y): '
                     + ', '.join('%s %+.2f%% %+.2f%%'
                                 % (c, 100 * g[0], 100 * g[1])
                                 for c, g in sorted(
                                     report['tilt_per_kpx'].items())))
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _bad_edges(sol, edges, frames, opts):
    return [e for e in edges if e['train'] and float(np.median(
        _edge_residuals_px(sol, e, frames))) > opts.edge_reject_px]


def _reseat(frames, sol, edges, opts):
    """Re-place frames the solve left stranded.

    Every edge passed its own geometric check (a few pixels on its own
    affine), so an edge the joint solution misses by hundreds of pixels
    usually means the frames on one side of it sit in the wrong basin, held
    there by their priors, and the robust kernel has switched the edge off
    instead of following it.  Keep the largest group of frames that agree
    with each other, then walk outwards over the remaining edges, strongest
    (most inliers) first, and seat each frame reached from the frame it was
    reached from through that pair's own affine.  Returns a
    new initial {k: B} for another solve, or None when nothing is stranded.
    """
    B, G = sol
    train = [e for e in edges if e['train']]
    if not train:
        return None
    res = [float(np.median(_edge_residuals_px(sol, e, frames))) for e in train]
    good = [r <= opts.edge_reject_px for r in res]
    if all(good):
        return None
    # A frame is stranded when the matches the solution misses outweigh, by
    # inlier count, the ones it honours: one weak agreeing match must not
    # vouch for a frame whose strong matches all disagree.
    w_good, w_bad = {}, {}
    for e, g in zip(train, good):
        for k in (e['i'], e['j']):
            d = w_good if g else w_bad
            d[k] = d.get(k, 0) + e['inliers']
    stranded = {k for k in w_bad if w_bad[k] > w_good.get(k, 0)}
    if not stranded:
        return None
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for e, g in zip(train, good):
        for k in (e['i'], e['j']):
            if k not in stranded:
                find(k)
        if g and e['i'] not in stranded and e['j'] not in stranded:
            parent[find(e['i'])] = find(e['j'])
    if not parent:
        return None
    size = {}
    for k in list(parent):
        size[find(k)] = size.get(find(k), 0) + 1
    root = max(size, key=size.get)
    placed = {k for k in parent if find(k) == root}
    adj = {}
    for n, e in enumerate(train):
        adj.setdefault(e['i'], []).append(n)
        adj.setdefault(e['j'], []).append(n)
    import heapq
    heap = []

    def push(k):
        for n in adj.get(k, ()):
            e = train[n]
            other = e['j'] if e['i'] == k else e['i']
            if other not in placed:
                heapq.heappush(heap, (-e['inliers'], n, k))
    for k in placed:
        push(k)
    newB = {k: v.copy() for k, v in B.items()}
    moved = 0
    while heap:
        _inl, n, src = heapq.heappop(heap)
        e = train[n]
        dst = e['j'] if e['i'] == src else e['i']
        if dst in placed:
            continue
        u = _rect(e['U'][:, :2], G[frames[e['i']]['cam']])
        v = _rect(e['V'][:, :2], G[frames[e['j']]['cam']])
        X, *_ = np.linalg.lstsq(np.c_[u, np.ones(len(u))], v, rcond=None)
        A = np.vstack([X.T, [0.0, 0.0, 1.0]])               # i -> j
        if abs(np.linalg.det(A[:2, :2])) < 1e-9:
            continue
        if src == e['i']:
            Bd = _h(newB[src]) @ np.linalg.inv(A)
        else:
            Bd = _h(newB[src]) @ A
        if dst in stranded:
            moved += 1
        newB[dst] = Bd[:2].copy()
        placed.add(dst)
        push(dst)
    return newB if moved else None


def _solve_with_reseat(frames, B0, edges, opts, px_per_unit, init=None,
                       say=None):
    sol = _solve(frames, B0, edges, opts, px_per_unit, init=init)
    for _ in range(max(0, int(opts.reseat_rounds))):
        n_bad = len(_bad_edges(sol, edges, frames, opts))
        if not n_bad:
            break
        seat = _reseat(frames, sol, edges, opts)
        if seat is None:
            break
        trial = _solve(frames, B0, edges, opts, px_per_unit,
                       init=(seat, sol[1]))
        n_new = len(_bad_edges(trial, edges, frames, opts))
        if say:
            say('re-seated stranded frames: pairs over %g px %d -> %d%s'
                % (opts.edge_reject_px, n_bad, n_new,
                   '' if n_new < n_bad else ' (not kept)'))
        if n_new >= n_bad:
            break
        sol = trial
    return sol


def _compose_T(frames, sol, k):
    """3x3 full-resolution pixels -> reference for frame k, or None when the
    solved placement is degenerate."""
    B, G = sol
    f = frames[k]
    g = G[f['cam']]
    norm = np.array([[1.0 / _PIX_NORM, 0.0, -f['width'] / 2.0 / _PIX_NORM],
                     [0.0, 1.0 / _PIX_NORM, -f['height'] / 2.0 / _PIX_NORM],
                     [0.0, 0.0, 1.0]])
    rect = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [g[0], g[1], 1.0]])
    T = _h(B[k]) @ rect @ norm
    T = T / T[2, 2]
    sv = np.linalg.svd(B[k][:, :2], compute_uv=False)
    # the tilt denominator must stay positive over the whole image
    den = [rect[2] @ norm @ np.array([x, y, 1.0])
           for x in (0.0, f['width']) for y in (0.0, f['height'])]
    if not np.all(np.isfinite(T)) or sv[1] <= 1e-12 \
            or sv[0] / sv[1] > 6.0 or min(den) < 0.3:
        return None
    return T


def _apply_h(T, p):
    q = np.c_[p, np.ones(len(p))] @ T.T
    return q[:, :2] / q[:, 2:3]


def _camera_positions(frames, T):
    """Ground position of the camera for every placed frame.

    The rig cameras at one trigger share one position: the ground point under
    the CENTER image centre (the side cameras are offset from it by their
    median lateral offset when CENTER is missing).  Only differences between
    triggers are ever used, so a constant error in this point cancels."""
    cen = {k: _centre(T[k], frames[k]) for k in T}
    by_t = {}
    for k in T:
        by_t.setdefault(frames[k]['timestep'], {})[frames[k]['cam']] = k
    ref = 'CENTER' if any('CENTER' in v for v in by_t.values()) else None
    if ref is None:                      # single camera or no CENTER folder
        return cen
    off = {}
    for cam in {frames[k]['cam'] for k in T}:
        d = [cen[v[cam]] - cen[v[ref]] for v in by_t.values()
             if cam in v and ref in v]
        off[cam] = np.median(d, axis=0) if d else np.zeros(2)
    N = {}
    for v in by_t.values():
        nt = cen[v[ref]] if ref in v else np.mean(
            [cen[k] - off[c] for c, k in v.items()], axis=0)
        for k in v.values():
            N[k] = nt
    return N


def _height_grids(frames, T, N, edges, corr, opts):
    """Per-frame grids of g = h / (H - h), the parallax of the terrain per
    unit of camera baseline.

    A flat mapping per image is exact only for ground on one level.  A point
    standing h above it, seen from altitude H, maps from frame A to frame B
    as
        x_B = T_B^-1( T_A(x_A) + g * (N_A - N_B) ),
    N being the camera ground positions.  Rocks a few metres high already
    shift by tens of pixels between consecutive frames, which is most of
    what the flat solution cannot fit.  For a true match the ground residual
    T_B(q) - T_A(p) is parallel to the baseline N_A - N_B, and g is its
    length in baseline units; all putative matches of every matched pair
    with a baseline are tested against that line and the survivors pooled
    into a coarse grid per frame.  Returns {k: 2-D float32 grid}.
    """
    cell = float(opts.height_cell_px)
    samples = {}
    for e in edges:
        i, j = e['i'], e['j']
        if i not in T or j not in T or not e['train']:
            continue
        d = N[i] - N[j]
        n2 = float(d @ d)
        if n2 < opts.height_min_baseline_m ** 2:
            continue                     # same trigger: nothing to measure
        pq = corr.putative(i, j)
        if pq is None or len(pq[0]) < 12:
            continue
        p, q = pq
        r = _apply_h(T[j], q) - _apply_h(T[i], p)
        g = r @ d / n2
        perp = np.linalg.norm(r - np.outer(g, d), axis=1)
        ok = ((perp <= opts.height_perp_m) & (g > opts.height_range[0])
              & (g < opts.height_range[1]))
        if ok.sum() < 12:
            continue
        samples.setdefault(i, []).append(np.c_[p[ok], g[ok]])
        samples.setdefault(j, []).append(np.c_[q[ok], g[ok]])
    grids = {}
    for k, lst in samples.items():
        sm = np.vstack(lst)
        nx = int(np.ceil(frames[k]['width'] / cell))
        ny = int(np.ceil(frames[k]['height'] / cell))
        gx = np.clip((sm[:, 0] / cell).astype(int), 0, nx - 1)
        gy = np.clip((sm[:, 1] / cell).astype(int), 0, ny - 1)
        flat = gy * nx + gx
        order = np.argsort(flat, kind='stable')
        grid = np.full(ny * nx, np.nan)
        cells, start, counts = np.unique(flat[order], return_index=True,
                                         return_counts=True)
        for c, s0, n in zip(cells, start, counts):
            if n >= opts.height_min_samples:
                grid[c] = np.median(sm[order[s0:s0 + n], 2])
        grid = grid.reshape(ny, nx)
        known = ~np.isnan(grid)
        if known.sum() < 6:
            continue
        yy, xx = np.nonzero(known)
        for y, x in zip(*np.nonzero(~known)):     # nearest measured cell
            n = int(np.argmin((yy - y) ** 2 + (xx - x) ** 2))
            grid[y, x] = grid[yy[n], xx[n]]
        grids[k] = image_kernels.median_blur(
            np.ascontiguousarray(grid, dtype=np.float32), 3)
    return grids


def _grid_at(grid, pts, cell):
    gy = np.clip((pts[:, 1] / cell).astype(int), 0, grid.shape[0] - 1)
    gx = np.clip((pts[:, 0] / cell).astype(int), 0, grid.shape[1] - 1)
    return grid[gy, gx].astype(np.float64)


def _height_correct_edges(frames, T, N, grids, edges, opts):
    """Replace each edge's target points by where they would be if the
    matched ground were on the reference surface, so the flat solve fits one
    consistent surface instead of an average over whatever heights each pair
    happened to match on."""
    cell = float(opts.height_cell_px)
    for e in edges:
        i, j = e['i'], e['j']
        if 'q_raw' not in e:
            e['q_raw'] = e['q']
        if i not in T or j not in T:
            continue
        if i in grids:
            g = _grid_at(grids[i], e['p'], cell)
        elif j in grids:
            g = _grid_at(grids[j], e['q_raw'], cell)
        else:
            continue
        shift = np.outer(g, N[i] - N[j])
        q = _apply_h(np.linalg.inv(T[j]), _apply_h(T[j], e['q_raw']) - shift)
        e['q'] = q
        e['V'] = _norm_pts(q, frames[j]['width'], frames[j]['height'])


def _centre(T, f):
    p = T @ np.array([f['width'] / 2.0, f['height'] / 2.0, 1.0])
    return p[:2] / p[2]


def _carry_to_unlinked(frames, T_init, T_out, linked, opts):
    """Move frames that have no image link along with their linked neighbours.

    A frame over open water keeps its metadata position, while the linked
    frames next to it are moved by the solve - by tens of metres when a whole
    pass is shifted onto an earlier one.  Left alone, the water frame then
    overlaps ground it never saw and suppresses real detections there.  The
    offset between metadata and imagery is close to constant along a pass,
    so each unlinked frame takes the ground shift of the nearest linked
    frames in trigger order (interpolated when it lies between two), from
    any rig camera, without crossing a break between passes.  Returns the
    number of frames moved.
    """
    idx = [k for k, f in enumerate(frames) if T_init[k] is not None
           and T_out[k] is not None and f.get('timestep') is not None]
    if not idx or not linked:
        return 0
    c0 = {k: _centre(T_init[k], frames[k]) for k in idx}
    # passes: split a camera's trigger sequence where the aircraft jumps
    seg_of = {}
    n_seg = 0
    for cam in sorted({frames[k]['cam'] for k in idx}, key=str):
        ks = sorted((k for k in idx if frames[k]['cam'] == cam),
                    key=lambda k: frames[k]['timestep'])
        steps = [np.linalg.norm(c0[b] - c0[a]) / max(
            1, frames[b]['timestep'] - frames[a]['timestep'])
            for a, b in zip(ks, ks[1:])]
        med = np.median(steps) if steps else 0.0
        cuts = set()
        for (a, b), st in zip(zip(ks, ks[1:]), steps):
            if (frames[b]['timestep'] - frames[a]['timestep'] > opts.carry_max_gap
                    or (med > 0 and st > 4.0 * med)):
                cuts.add(b)
        cam_seg = 0
        for k in ks:
            cam_seg += k in cuts
            seg_of[k] = (cam, cam_seg)
    # time range of each pass, to accept donors from the other cameras
    span = {}
    for k, sg in seg_of.items():
        t = frames[k]['timestep']
        lo, hi = span.get(sg, (t, t))
        span[sg] = (min(lo, t), max(hi, t))
    shift = {k: _centre(T_out[k], frames[k]) - c0[k] for k in idx if k in linked}
    donors = sorted(((frames[k]['timestep'], str(frames[k]['cam']), k)
                     for k in shift))
    moved = 0
    for k in idx:
        if k in linked:
            continue
        t = frames[k]['timestep']
        lo, hi = span[seg_of[k]]
        cand = [(abs(dt - t), dc != str(frames[k]['cam']), dt, d)
                for dt, dc, d in donors if lo <= dt <= hi]
        if not cand:
            continue
        before = [c for c in cand if c[2] <= t]
        after = [c for c in cand if c[2] >= t]
        if before and after:
            b, a_ = min(before), min(after)
            if b[2] == a_[2]:
                s = shift[min(b, a_)[3]]
            else:
                w = (t - b[2]) / float(a_[2] - b[2])
                s = (1.0 - w) * shift[b[3]] + w * shift[a_[3]]
        else:
            s = shift[min(cand)[3]]
        if not np.all(np.isfinite(s)):
            continue
        # keep the solved shape of the frame, set its position
        s = (c0[k] + s) - _centre(T_out[k], frames[k])
        M = np.eye(3)
        M[:2, 2] = s
        T_out[k] = M @ T_out[k]
        moved += 1
    return moved


def refine_placements(site_folder, frames, opts=None, edges_out=None):
    """Jointly refine image placements.

    frames: list of dicts with
        rel       image path relative to site_folder (or absolute)
        cam       camera tag (any hashable; None for single-camera surveys)
        timestep  shared trigger index (orders frames, pairs rig cameras)
        T         3x3 pixel -> reference transform, or None if unplaced
        width, height
        is_water  (optional) open-water frame: not matched
        label     (optional) background class; 'coastal' water frames match
    Returns (T_refined, report): T_refined is a list parallel to `frames`
    (3x3 arrays, None where the input was None); report is a dict (see
    :func:`format_report`). Frames keep their input transform when nothing
    could be measured.
    """
    opts = opts or RefineOptions()
    t0 = time.time()

    def say(msg):
        if opts.verbose:
            print('    refine: ' + msg, flush=True)

    n = len(frames)
    A0 = [None] * n
    for k, f in enumerate(frames):
        if f.get('T') is None:
            continue
        A = _affine_of(f['T'], f['width'], f['height'])
        sv = np.linalg.svd(A[:, :2], compute_uv=False)
        if np.all(np.isfinite(A)) and sv[1] > 1e-12 and sv[0] / sv[1] < 6.0:
            A0[k] = A
    placed = [k for k in range(n) if A0[k] is not None]
    T_out = [None if f.get('T') is None else np.asarray(f['T'], np.float64)
             for f in frames]
    report = {'frames': n, 'candidates': {}, 'matched': {},
              'before': {'train': {}, 'holdout': {}},
              'after': {'train': {}, 'holdout': {}},
              'rejected_edges': 0, 'frames_with_edges': 0, 'seconds': 0.0}
    if len(placed) < 2:
        return T_out, report

    # reference units per pixel -> pixels per reference unit (px per metre)
    px_per_unit = float(np.median([
        1.0 / np.sqrt(abs(np.linalg.det(A0[k][:, :2]))) for k in placed]))

    paths = [f['rel'] if os.path.isabs(f['rel'])
             else os.path.join(site_folder, f['rel']) for f in frames]
    store = _FeatureStore(paths, opts)
    matcher = _Matcher(opts.use_gpu)
    learned, use_sift = None, True
    if 'lightglue' in opts.matcher:
        from viame.measurement import registration_learned as _rl
        why = _rl.unavailable()
        if why:
            say('learned matcher not used: %s' % why)
        else:
            learned = _rl.LearnedMatcher(
                paths, [(f['width'], f['height']) for f in frames], A0,
                scale=opts.learned_scale,
                max_keypoints=opts.learned_keypoints)
            use_sift = 'sift' in opts.matcher
    corr = _Correspondences(store, matcher, opts, learned, use_sift)
    rng = np.random.RandomState(opts.seed)
    B0 = {k: _to_norm(A0[k], frames[k]['width'], frames[k]['height'])
          for k in placed}

    def hold_out(new_edges):
        # Evaluation only: withhold a random share of the REDUNDANT pairs.
        # Pairs on a random spanning forest always train, so every held-out
        # pair still has its two images connected through other measured
        # pairs - its residual is then a cycle-consistency error of the
        # solution, not a measure of a frame left with no link at all.
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for e in edges:                 # earlier rounds' training pairs
            if e['train']:
                parent[find(e['i'])] = find(e['j'])
        spare = []
        for k in rng.permutation(len(new_edges)):
            a_, b_ = find(new_edges[k]['i']), find(new_edges[k]['j'])
            if a_ != b_:
                parent[a_] = b_
            else:
                spare.append(k)
        n_hold = min(len(spare),
                     int(round(opts.holdout_frac * len(new_edges))))
        for k in spare[:n_hold]:
            new_edges[k]['train'] = False

    edges, tried, sol = [], {}, None
    for rnd in range(max(1, opts.rounds)):
        # Round 1 reads candidate pairs off the initial placement (revisits
        # with a wide tolerance); later rounds re-read them off the refined
        # placement, which finds the pairs the initial placement hid and
        # retries failed ones with a better prediction.
        if sol is None:
            cur = {k: A0[k] for k in placed}
            pairs = _candidate_pairs(frames, A0, opts)
        else:
            cur = {k: _from_norm(sol[0][k], frames[k]['width'],
                                 frames[k]['height']) for k in placed}
            pairs = _candidate_pairs(
                frames, [cur.get(k) for k in range(n)], opts,
                loop_pad=opts.footprint_pad_m)
            if learned is not None:
                n_re = learned.update_placements(cur)
                if n_re:
                    say('learned features of %d re-oriented frames are '
                        'extracted again' % n_re)
        done = {(e['i'], e['j']) for e in edges}
        pairs = [p for p in pairs if (p[0], p[1]) not in done
                 and tried.get((p[0], p[1]), 0) < 2]
        for i, j, cls, _ in pairs:
            if (i, j) not in tried:
                report['candidates'][cls] = \
                    report['candidates'].get(cls, 0) + 1
        say('round %d: %d candidate pairs (%s)' % (
            rnd + 1, len(pairs), ', '.join(
                '%s %d' % (c, sum(1 for p in pairs if p[2] == c))
                for c in ('seq', 'xcam', 'loop'))))
        if not pairs:
            break
        corr.prefetch(sorted({k for i, j, _, _ in pairs for k in (i, j)}),
                      progress=say)
        t1 = time.time()
        new_edges = []
        for n_done, (i, j, cls, ov) in enumerate(sorted(pairs)):
            tried[(i, j)] = tried.get((i, j), 0) + 1
            if (n_done + 1) % 500 == 0:
                say('matched %d/%d pairs [%.0f s]'
                    % (n_done + 1, len(pairs), time.time() - t1))
            P = (np.linalg.inv(_h(cur[j])) @ _h(cur[i]))[:2]
            # revisit pairs get the wide search only while their placement
            # is still the initial one
            m = _match_pair(corr.putative(i, j), P, opts,
                            wide=(cls == 'loop' and sol is None))
            if m is None:
                continue
            p_, q_, n_inl = m
            new_edges.append({
                'i': i, 'j': j, 'cls': cls, 'overlap': ov, 'inliers': n_inl,
                'p': p_, 'q': q_,
                'U': _norm_pts(p_, frames[i]['width'], frames[i]['height']),
                'V': _norm_pts(q_, frames[j]['width'], frames[j]['height']),
                'train': True})
            report['matched'][cls] = report['matched'].get(cls, 0) + 1
        say('round %d: %d/%d pairs matched [%.0f s]'
            % (rnd + 1, len(new_edges), len(pairs), time.time() - t1))
        if not new_edges:
            break
        if opts.holdout_frac > 0:
            hold_out(new_edges)
        edges.extend(new_edges)
        sol = _solve_with_reseat(frames, B0, edges, opts, px_per_unit,
                                 init=sol, say=say)
    if not edges:
        return T_out, report

    grids, cam_pos = {}, {}
    if opts.solve_height:
        for _ in range(max(1, int(opts.height_rounds))):
            T_now = {k: _compose_T(frames, sol, k) for k in placed}
            T_now = {k: v for k, v in T_now.items() if v is not None}
            cam_pos = _camera_positions(frames, T_now)
            grids = _height_grids(frames, T_now, cam_pos, edges, corr,
                                  opts)
            if not grids:
                break
            _height_correct_edges(frames, T_now, cam_pos, grids, edges, opts)
            sol = _solve_with_reseat(frames, B0, edges, opts, px_per_unit,
                                     init=sol, say=say)
        if grids:
            # grids that belong to the final placement
            T_now = {k: _compose_T(frames, sol, k) for k in placed}
            T_now = {k: v for k, v in T_now.items() if v is not None}
            cam_pos = _camera_positions(frames, T_now)
            grids = _height_grids(frames, T_now, cam_pos, edges, corr,
                                  opts)
            span = [float(g.max() - g.min()) for g in grids.values()]
            say('terrain height grids for %d frames; median spread %.3f of '
                'the baseline' % (len(grids), np.median(span) if span else 0))

    B, G = sol
    sol0 = (B0, {c: np.zeros(2) for c in G})
    for tag, tr in (('train', True), ('holdout', False)):
        report['before'][tag] = _summarise(edges, sol0, frames, tr)
        report['after'][tag] = _summarise(edges, sol, frames, tr)
    touched = set()
    for e in edges:
        e['residual_px'] = float(np.median(_edge_residuals_px(sol, e, frames)))
        e['initial_px'] = float(np.median(_edge_residuals_px(sol0, e, frames)))
        if e['train'] and e['residual_px'] > opts.edge_reject_px:
            report['rejected_edges'] += 1
        elif e['train']:
            touched.update((e['i'], e['j']))
    report['frames_with_edges'] = len(touched)
    report['px_per_unit'] = px_per_unit
    if opts.solve_distortion:
        # radial distortion as the displacement at the image corner, pixels
        report['distortion_corner_px'] = {
            str(c): float(g[2] * max(
                (0.5 * np.hypot(frames[k]['width'], frames[k]['height'])
                 / _PIX_NORM) ** 3 * _PIX_NORM
                for k in placed if frames[k]['cam'] == c))
            for c, g in G.items() if len(g) > 2}
    # tilt as the footprint-scale change across 1000 px of image
    report['tilt_per_kpx'] = {str(c): [float(g[0]), float(g[1])]
                              for c, g in G.items()}
    report['seconds'] = time.time() - t0

    for k in placed:
        T = _compose_T(frames, sol, k)
        if T is not None:
            T_out[k] = T                # else keep the initial placement
    if opts.carry_to_unlinked:
        T_init = [None if f.get('T') is None
                  else np.asarray(f['T'], np.float64) for f in frames]
        report['carried'] = _carry_to_unlinked(frames, T_init, T_out,
                                               touched, opts)
    if grids:
        # Camera positions are recomputed from the final placements, carried
        # frames included, so that every frame has one.
        T_fin = {k: T_out[k] for k in range(n) if T_out[k] is not None}
        pos = _camera_positions(frames, T_fin)
        report['height'] = {
            'cell_px': float(opts.height_cell_px),
            'grids': {k: grids[k] for k in grids if k in T_fin},
            'camera_xy': {k: np.asarray(v, np.float64) for k, v in pos.items()},
        }
    if edges_out is not None:
        edges_out.extend(edges)
    if opts.verbose:
        for line in format_report(report).splitlines():
            say(line)
        if report.get('carried'):
            say('correction carried to %d frames without image links'
                % report['carried'])
    return T_out, report
