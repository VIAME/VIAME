# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Learned correspondences (ALIKED keypoints matched by LightGlue) as an
optional source of matches for :mod:`registration_refine`.

SIFT with a ratio test finds few matches between frames of the same ground
taken minutes apart on another pass (different sun glint, moved animals,
another viewing direction) and between frames of strongly three-dimensional
terrain.  A learned detector and matcher keeps many more of those pairs.

Neither network is rotation invariant, and repeat passes are routinely flown
in the opposite direction.  Every image is therefore resampled north-up from
its initial placement before extraction, so that two frames of the same
ground differ only by the error of that placement (a few degrees); the
keypoints are mapped back to the original pixels afterwards.

Needs the ``lightglue`` package (https://github.com/cvg/LightGlue, Apache-2.0;
ALIKED is BSD-3-Clause) and its dependency ``kornia``; the weights are
downloaded by torch.hub on first use.  Without them :func:`unavailable`
gives the reason and the caller stays with SIFT.
"""

import collections
import math

import numpy as np


def unavailable():
    """None when the learned matcher can be used, else the reason."""
    try:
        import torch                                    # noqa: F401
    except Exception as e:
        return 'torch not importable (%s)' % e
    try:
        from lightglue import ALIKED, LightGlue         # noqa: F401
    except Exception as e:
        return 'lightglue not importable (%s)' % e
    return None


def north_up_warp(A, width, height, scale):
    """2x3 map from original pixels to a north-up copy at `scale`, and the
    (width, height) of that copy.

    `A` is the image's 2x3 pixel -> reference (east, north) affine.  The copy
    has east to the right and north up; it is a pure rotation of the image
    when the placement has the handedness of a camera looking down, which
    leaves the image content unmirrored."""
    phi = math.atan2(A[1, 0], A[0, 0])        # direction of image x
    c, s = math.cos(phi), math.sin(phi)
    L = scale * np.array([[c, s], [-s, c]])
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]],
                       np.float64) @ L.T
    lo = corners.min(0)
    size = np.ceil(corners.max(0) - lo).astype(int) + 1
    return np.hstack([L, -lo[:, None]]), (int(size[0]), int(size[1]))


class LearnedMatcher:
    """ALIKED features per image (extracted once, north-up) and LightGlue
    matches per image pair, in original pixel coordinates."""

    def __init__(self, paths, sizes, placements, scale=0.25,
                 max_keypoints=4096, cache_pairs=4096):
        """paths[k], sizes[k] = (width, height), placements[k] = 2x3 pixel ->
        reference affine or None (no rotation) per image."""
        import torch
        from lightglue import ALIKED, LightGlue
        self.torch = torch
        self.dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.paths, self.sizes = paths, sizes
        self.placements = list(placements)
        self.scale = float(scale)
        self.extractor = ALIKED(
            max_num_keypoints=int(max_keypoints)).eval().to(self.dev)
        self.matcher = LightGlue(features='aliked').eval().to(self.dev)
        self.feats = {}
        self._pairs = collections.OrderedDict()
        self._cache_pairs = cache_pairs

    def _extract(self, k):
        from PIL import Image
        from viame import image_kernels
        torch = self.torch
        w, h = self.sizes[k]
        # decode a JPEG reduced when the scale allows it (much faster, no
        # aliasing), as cv2's IMREAD_REDUCED_COLOR_2/_4 did; any other image
        # is read whole, and the factors below follow whatever was decoded
        red = 4 if self.scale <= 0.25 else (2 if self.scale <= 0.5 else 1)
        try:
            with Image.open(str(self.paths[k])) as image:
                if red > 1 and image.format == 'JPEG':
                    iw, ih = image.size
                    image.draft('RGB', (iw // red, ih // red))
                img = np.array(image.convert('RGB'))
        except OSError:
            return None
        sx, sy = w / float(img.shape[1]), h / float(img.shape[0])
        A = self.placements[k]
        if A is None:
            A = np.array([[1.0, 0, 0], [0, -1.0, 0]])
        W, size = north_up_warp(np.asarray(A, np.float64), w, h, self.scale)
        # original px -> decoded px is diag(1/sx, 1/sy)
        Wd = W.copy()
        Wd[:, 0] *= sx
        Wd[:, 1] *= sy
        rgb = image_kernels.warp_affine(img, Wd, width=size[0],
                                        height=size[1])
        t = torch.from_numpy(np.ascontiguousarray(rgb))
        t = t.permute(2, 0, 1).float().div_(255.0)
        with torch.inference_mode():
            f = self.extractor.extract(t.to(self.dev), resize=None)
        kp = f['keypoints'][0]
        Wi = np.linalg.inv(np.vstack([W, [0, 0, 1.0]]))[:2]
        src = kp.double().cpu().numpy() @ Wi[:, :2].T + Wi[:, 2]
        # drop keypoints on the border of the resampled image content
        m = 8.0 / self.scale
        ok = ((src[:, 0] > m) & (src[:, 0] < w - m)
              & (src[:, 1] > m) & (src[:, 1] < h - m))
        if ok.sum() < 8:
            return None
        okt = torch.from_numpy(ok).to(kp.device)
        return {'src': src[ok],
                'keypoints': kp[okt].cpu(),
                'descriptors': f['descriptors'][0][okt].half().cpu(),
                'image_size': torch.tensor([float(size[0]), float(size[1])])}

    def update_placements(self, placements, min_change_deg=8.0):
        """Take refined placements ({k: 2x3 affine}); images whose
        orientation changed by more than `min_change_deg` are extracted
        again north-up.  Returns how many."""
        n = 0
        for k, A in placements.items():
            old = self.placements[k]
            if A is None:
                continue
            if old is not None:
                d = math.degrees(math.atan2(A[1, 0], A[0, 0])
                                 - math.atan2(old[1, 0], old[0, 0]))
                if abs((d + 180.0) % 360.0 - 180.0) <= min_change_deg:
                    continue
            self.placements[k] = np.array(A, np.float64)
            if self.feats.pop(k, None) is not None:
                n += 1
            for key in [key for key in self._pairs if k in key]:
                del self._pairs[key]
        return n

    def get(self, k):
        if k not in self.feats:
            try:
                self.feats[k] = self._extract(k)
            except RuntimeError:            # e.g. out of GPU memory
                self.torch.cuda.empty_cache()
                self.feats[k] = None
        return self.feats[k]

    def match(self, i, j):
        """(pts_i, pts_j) matched original-pixel points (float64 Nx2), or
        None when either image has no features."""
        key = (i, j)
        hit = self._pairs.get(key)
        if hit is not None:
            return hit if len(hit[0]) else None
        fi, fj = self.get(i), self.get(j)
        empty = (np.zeros((0, 2)), np.zeros((0, 2)))
        if fi is None or fj is None:
            out = empty
        else:
            torch = self.torch

            def pack(f):
                return {'keypoints': f['keypoints'][None].to(self.dev),
                        'descriptors':
                            f['descriptors'][None].float().to(self.dev),
                        'image_size': f['image_size'][None].to(self.dev)}
            try:
                with torch.inference_mode():
                    r = self.matcher({'image0': pack(fi), 'image1': pack(fj)})
                m = r['matches'][0].cpu().numpy()
                out = (fi['src'][m[:, 0]], fj['src'][m[:, 1]])
            except RuntimeError:
                torch.cuda.empty_cache()
                out = empty
        self._pairs[key] = out
        while len(self._pairs) > self._cache_pairs:
            self._pairs.popitem(last=False)
        return out if len(out[0]) else None
