# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

import logging
import os

import numpy as np

from viame.processes.base import ViameProcess
from viame.pipeline import process
from viame.types import (
    BoundingBoxD, DetectedObject, DetectedObjectSet, DetectedObjectType,
)

from viame.object_trackers.multicam_homog_tracker import MultiHomographyF2F, diff_homogs
from viame.object_trackers.simple_homog_tracker import (
    Homography, Transformer, add_declare_config,
    get_DetectedObject_bbox, to_DetectedObject_list, wrap_F2FHomography,
)
from viame.image_processing.stabilize_many_images import (
    add_declare_input_port, add_declare_output_port,
)

logger = logging.getLogger(__name__)

# (homogs, sizes, names): the source frames that suppress a camera. `names`
# runs parallel to `sizes` (one source-image filename per suppressing frame) so
# each suppression-region polygon can be traced back to the frame it came from.
zero_homog_and_size = (np.empty((0, 3, 3)), np.empty((0, 2), dtype=int),
                       np.empty(0, dtype=object))

def get_self_suppression_homogs_and_sizes(multihomog, sizes, names):
    """Get suppression homographies, sizes and source names within a timestep

    Returns a value suitable for supplying as arg_suppress_boxes's
    suppression_homogs_and_sizes argument.

    """
    return [
        zero_homog_and_size if cam == hc else (to_curr[s], sizes[s], names[s])
        for cam, to_curr in enumerate(diff_homogs(
                multihomog.homogs, multihomog.homogs,
        ))
        for hc in [len(multihomog) // 2]
        # XXX This choice of suppression is very tied to how
        # stabilize_many_images works
        for s in [np.s_[min(cam + 1, hc):max(cam, hc + 1)]]
    ]

def concat_suppression_homogs_and_sizes(*args):
    """Combine multiple values suitable for supplying as
    arg_suppress_boxes's suppression_homogs_and_sizes argument into
    one

    """
    if not args:
        raise ValueError("At least one argument required")
    ncam = len(args[0])
    if any(len(arg) != ncam for arg in args):
        raise ValueError("Arguments must have a consistent number of cameras")
    result = []
    for args_single_cam in zip(*args):
        homogs, sizes, names = zip(*args_single_cam)
        result.append((np.concatenate(homogs), np.concatenate(sizes),
                       np.concatenate(names)))
    return result

def arg_suppress_boxes(box_lists, suppression_homogs_and_sizes):
    """Compute whether bounding boxes should be kept after suppression

    Arguments:
    - box_lists (list[list[.simple_homog_tracker.BBox]]): bounding
      boxes, where the elements of the outer list correspond to the
      different cameras
    - suppression_homogs_and_sizes (list[tuple[ndarray, ndarray]]):
      transformations to previous frames and those frames' sizes.  The
      elements of the list correspond to the different cameras.  Each
      pair holds:
      - homogs: Nx3x3 ndarray whose first dimension corresponds to
        the previous frames that suppress detections for this camera.
        Each element is a homography that warps camera coordinates to
        previous-frame coordinates.
      - sizes: Nx2 ndarray with the image sizes of the previous frames

    Returns list[list[bool]], False when the corresponding BBox's
    center should have been in a previous frame.

    """
    def center_in_bounds(box, homogs, sizes, _names=None):
        transform = Homography.matrix_transform
        tc = np.squeeze(transform(homogs, box.center[:, np.newaxis]), -1)
        return ((0 <= tc) & (tc < sizes)).all(-1).any(-1)
    # XXX This could perhaps be vectorized with Numpy
    return [[not center_in_bounds(b, *shs) for b in boxes]
            for boxes, shs in zip(box_lists, suppression_homogs_and_sizes)]

class HeightModel:
    """The terrain-height model the registration node writes with
    export_height: per image a grid of parallax per unit of camera baseline
    and the camera's ground position.

    One homography per image places flat ground exactly and misplaces ground
    standing above or below it, by an amount proportional to how far apart
    the two cameras were.  A pixel x of image A maps into image B as
    H_B^-1( H_A(x) + grid_A(x) * (camera_A - camera_B) ).

    """
    def __init__(self, path):
        with np.load(path) as z:
            self.cell = max(1, int(z['cell']))
            self.grid = {k[len('grid__'):]: np.nan_to_num(z[k])
                         for k in z.files if k.startswith('grid__')}
            self.camera = {k[len('camera__'):]: np.asarray(z[k], dtype=float)
                           for k in z.files if k.startswith('camera__')}

    def parallax(self, name, points):
        """Grid value at each of the Nx2 pixel positions of image `name`, or
        None when the model does not cover that image"""
        name = os.path.basename(str(name or ''))
        grid = self.grid.get(name)
        if grid is None or name not in self.camera:
            return None
        gy = np.clip((points[:, 1] // self.cell).astype(int), 0, grid.shape[0] - 1)
        gx = np.clip((points[:, 0] // self.cell).astype(int), 0, grid.shape[1] - 1)
        return grid[gy, gx]

def map_points_to_frames(points, cam_homog, cam_name, homogs, names,
                         height=None):
    """Positions of Nx2 points of one camera in each of its suppressing frames

    homogs (Fx3x3) warp the camera's pixels to each frame's pixels and
    cam_homog (3x3) to the reference.  Returns an FxNx2 ndarray.  With a
    HeightModel the terrain height under each point is accounted for,
    wherever the model covers both images.

    """
    if len(homogs) == 0 or len(points) == 0:
        return np.empty((len(homogs), len(points), 2))
    out = np.swapaxes(Homography.matrix_transform(homogs, points.T), -1, -2)
    if height is None:
        return out
    par = height.parallax(cam_name, points)
    if par is None or not par.any():
        return out
    cam_xy = height.camera[os.path.basename(str(cam_name))]
    try:
        from_ref = np.linalg.inv(cam_homog)
    except np.linalg.LinAlgError:
        return out
    ref = Homography.matrix_transform(cam_homog, points.T).T
    out = np.array(out)
    for j, name in enumerate(names):
        other_xy = height.camera.get(os.path.basename(str(name or '')))
        if other_xy is None:
            continue
        shifted = ref + par[:, np.newaxis] * (cam_xy - other_xy)
        out[j] = Homography.matrix_transform(homogs[j] @ from_ref, shifted.T).T
    return out

def points_in_frames(mapped, sizes):
    """FxN bool: which of the mapped points (FxNx2) fall inside each frame"""
    return ((0 <= mapped) & (mapped < sizes[:, np.newaxis, :])).all(-1)

def best_view_detections(scores, mapped, inside, names, memory, *,
                         count_threshold, low_threshold, radius,
                         method='mean'):
    """Which detections of one camera to count here although an earlier
    frame covers them

    The region rule counts an animal in the first frame that saw it.  When
    the detector scored it below the counting threshold there and above it
    here, it is counted nowhere.  A detection is returned True when

    - it scores at least count_threshold,
    - an earlier frame covering it holds a detection within radius pixels of
      where it maps, scoring at least low_threshold,
    - no covering earlier frame holds such a detection at or above
      count_threshold (the animal is already counted there), and
    - the mean of its score and the best earlier score reaches
      count_threshold (method 'mean'; with 'max' the better of the two
      scores decides, which the first condition already settles).

    A detection that fires in this view only gets nothing from this: the
    region rule still drops it, which is most of what keeps false alarms out
    of the counts.  Measured on four 2024 rig sites against analyst truth
    (3290 animals, threshold 0.3, low 0.1, radius 100): animals counted
    exactly once 96.8% -> 97.9%, lost 2.7% -> 1.6%, duplicates unchanged at
    0.2%, detections counted 3311 -> 3378.  Choosing the settings on three
    of the sites and scoring the fourth gives the same 97.9%, and picks
    method 'max' with low 0.02 every time (98.1%, duplicates 0.2%).

    memory maps a source image name to (Mx2 centres, M scores).

    """
    best = np.full(len(scores), -1.0)
    for j, name in enumerate(names):
        if not inside[j].any():
            continue
        seen = memory.get(os.path.basename(str(name or '')))
        if seen is None or len(seen[0]) == 0:
            continue
        dist = np.linalg.norm(
            mapped[j][:, np.newaxis] - seen[0][np.newaxis], axis=-1)
        near = np.where(dist <= radius, seen[1][np.newaxis], -1.0).max(-1)
        best = np.where(inside[j], np.maximum(best, near), best)
    return (
        (scores >= count_threshold) & inside.any(0)
        & (best >= low_threshold) & (best < count_threshold)
        & ((method == 'max') | ((scores + best) / 2 >= count_threshold))
    )

def link_sightings(mapped, inside, names, memory, next_id, radius,
                   align=True, scores=None, strong_score=0.3):
    """Give each detection of one camera the id of the earlier detection it
    lands on, or a new id

    A detection takes the id of the nearest detection, within radius pixels
    of where it maps, in any earlier frame covering it.  Each earlier id is
    handed to at most one detection of this camera (nearest first), so two
    animals side by side do not collapse into one sighting.  Ids therefore
    follow an animal through every frame and camera that saw it, as far as
    the registration places it within radius.

    Pairs in which both detections score at least strong_score are settled
    before the rest, so a faint box beside an animal cannot take the id
    its real detection should get.  The shift common to a frame pair's
    mutual nearest neighbours is taken out before pairing (align), which
    absorbs most of a placement error.  On four 2024 rig sites (3253 truth
    animals with two or more views, radius 50): every view of the animal in
    one sighting for 66% without either, 77% with both.

    memory maps a source image name to (Mx2 centres, M ids[, M scores]).
    Returns
    (ids, offsets, next_id); offsets holds the distance in pixels to the
    detection the id came from, NaN where the id is new.

    """
    count = mapped.shape[1] if len(mapped) else inside.shape[-1]
    ids = np.full(count, -1, dtype=int)
    offsets = np.full(count, np.nan)
    candidates = []
    for j, name in enumerate(names):
        if not inside[j].any():
            continue
        seen = memory.get(os.path.basename(str(name or '')))
        if seen is None or len(seen[0]) == 0:
            continue
        delta = mapped[j][:, np.newaxis] - seen[0][np.newaxis]
        dist = np.linalg.norm(delta, axis=-1)
        if align:
            # The placement of a frame pair is typically off by one shift
            # common to its animals; take it out before pairing, so a
            # neighbour does not end up nearer than the animal itself
            for _ in range(2):
                rows = np.flatnonzero(inside[j] & (dist.min(-1) <= radius))
                cols = dist[rows].argmin(-1)
                mutual = dist[:, cols].argmin(0) == rows
                if mutual.sum() < 3:
                    break
                shift = np.median(delta[rows[mutual], cols[mutual]], axis=0)
                delta = delta - shift
                dist = np.linalg.norm(delta, axis=-1)
        for i, k in zip(*np.nonzero((dist <= radius) & inside[j][:, np.newaxis])):
            weak = (scores is not None and len(seen) > 2 and not (
                scores[i] >= strong_score and seen[2][k] >= strong_score))
            candidates.append((weak, dist[i, k], i, seen[1][k]))
    taken = set()
    for _, dist, i, sid in sorted(candidates):
        if ids[i] < 0 and sid not in taken:
            ids[i], offsets[i] = sid, dist
            taken.add(sid)
    for i in np.flatnonzero(ids < 0):
        ids[i] = next_id
        next_id += 1
    return ids, offsets, next_id

def get_all_other_current_homogs_and_sizes(multihomog, sizes, names):
    """Get every other camera of the current timestep, in both directions

    Unlike get_self_suppression_homogs_and_sizes, which only pairs cameras in
    the direction used for suppression, this returns, for each camera, the
    homographies to all other current-timestep cameras.  Used for the
    boundary-cutoff check, where coverage by any related frame matters
    regardless of which of the pair suppresses the other.

    """
    return [
        (np.concatenate([to_curr[:cam], to_curr[cam + 1:]]),
         np.concatenate([sizes[:cam], sizes[cam + 1:]]),
         np.concatenate([names[:cam], names[cam + 1:]]))
        for cam, to_curr in enumerate(diff_homogs(
                multihomog.homogs, multihomog.homogs,
        ))
    ]

def get_detection_points(do):
    """Get an Nx2 ndarray outlining a detection: its polygon if it has one,
    else the corners of its bounding box"""
    flat = do.get_flattened_polygon()
    if flat:
        points = np.asarray(flat, dtype=float).reshape(-1, 2)
        if len(points) >= 3:
            return points
    bbox = get_DetectedObject_bbox(do)
    return np.array([
        [bbox.xmin, bbox.ymin], [bbox.xmax, bbox.ymin],
        [bbox.xmax, bbox.ymax], [bbox.xmin, bbox.ymax],
    ], dtype=float)

def get_boundary_points(points, size, threshold):
    """Of an Nx2 ndarray of points, those within threshold pixels of the
    boundary of an image of the given (width, height) size"""
    width, height = size
    near = (
        (points[:, 0] <= threshold) | (points[:, 1] <= threshold)
        | (points[:, 0] >= width - 1 - threshold)
        | (points[:, 1] >= height - 1 - threshold)
    )
    return points[near]

def mark_boundary_suppressed(do_lists, sizes, boundary_homogs_and_sizes,
                             threshold, attribute, exclude=True):
    """Mark detections cut off by the image boundary as suppressed

    A detection whose outline (polygon if present, else bounding box) comes
    within `threshold` pixels of the image boundary is considered cut off by
    it.  If any of those near-boundary points also falls inside another
    related frame -- i.e. the boundary area appears in another image, where
    this image's field of view is drawn as a suppression region -- the
    detection is marked with a `:<attribute>=true` note, which serializes to
    a `(atr) <attribute> true` detection attribute in VIAME CSV.  Downstream
    (DIVE) displays such detections as the suppression type and excludes
    them from its own type's counts without hiding them.

    When some related frame contains the WHOLE detection clear of its own
    boundary band -- i.e. the object appears uncut there -- the frame where
    it sits most interior is linked with the same `:source_image=` note the
    suppression regions carry, pointing reviewers at the image most likely
    to show the object clearly.

    With `exclude` false only the `:source_image=` link is written and the
    detection keeps its type and stays in the counts.  The exclusion and the
    centre-in-region suppression are two rules for the same animal: when more
    than half of it is visible in the cut-off view, its full view in the
    other frame has its centre inside this frame and is suppressed there, so
    excluding the cut-off view as well counts the animal zero times.
    Measured on four 2024 rig sites against analyst truth (3290 animals):
    94.2% of animals counted exactly once with the exclusion, 96.9% without;
    duplicates stay under 0.3% either way.

    """
    for dos, size, (homogs, src_sizes, names) in zip(
            do_lists, sizes, boundary_homogs_and_sizes):
        if len(homogs) == 0:
            continue
        for do in dos:
            all_points = get_detection_points(do)
            points = get_boundary_points(all_points, size, threshold)
            if len(points) == 0:
                continue
            # (n_homogs, 2, n_points) positions of the near-boundary points
            # in each related frame
            transformed = Homography.matrix_transform(homogs, points.T)
            in_bounds = (
                (0 <= transformed) & (transformed < src_sizes[:, :, np.newaxis])
            ).all(-2).any()
            if in_bounds:
                note = ':' + attribute + '=true'
                if exclude and note not in do.notes:
                    do.add_note(note)
                # Best alternative view: transform the FULL outline into each
                # related frame and score by its margin from that frame's
                # boundary; link the frame where the detection sits deepest
                # inside, provided it clears the boundary band there (the
                # object is genuinely uncut in that image).
                t_all = Homography.matrix_transform(homogs, all_points.T)
                margins = np.minimum(
                    t_all.min(axis=-1),                      # left/top
                    (src_sizes - 1) - t_all.max(axis=-1),    # right/bottom
                ).min(axis=-1)
                best = int(np.argmax(margins))
                if margins[best] > threshold and names[best] is not None:
                    src = ':source_image=' + os.path.basename(str(names[best]))
                    if src not in do.notes:
                        do.add_note(src)

def clip_poly(poly, scores):
    """Clip a poly, only keeping points with a nonnegative score"""
    result = []
    for i in range(len(poly)):
        p1, p2 = poly[i], poly[(i + 1) % len(poly)]
        s1, s2 = scores[i], scores[(i + 1) % len(poly)]
        if s1 == 0:
            result.append(p1)
        else:
            if s1 > 0:
                result.append(p1)
            if s2 != 0 and (s1 > 0) != (s2 > 0):
                result.append((s2 * p1 - s1 * p2) / (s2 - s1))
    return result and np.stack(result)

def transform_poly_to_polys(poly, homog, clip_size):
    """Transform a convex polygon into zero to two clipped polygons

    Polygons are represented as Nx2 array-likes

    """
    # Convert to homogeneous coordinates
    poly = np.concatenate([poly, np.ones((len(poly), 1))], axis=1)
    # Transform (ensuring homog has a non-negative determinant)
    tpoly = poly @ (-homog if np.linalg.det(homog) < 0 else homog).T
    # Cut polygon if needed
    tpolys = [
        clip_poly(tpoly, tpoly[:, 2]),
        clip_poly(-tpoly, -tpoly[:, 2])[::-1],
    ]
    tpolys = [poly for poly in tpolys if len(poly) and (poly[:, 2] != 0).any()]
    if not tpolys:
        raise ValueError("All transformed points lie in camera ground plane")
    # Clip to size
    def clip(poly, scorers):
        for scorer in scorers:
            poly = clip_poly(poly, poly @ scorer)
            if len(poly) == 0:
                break
        return poly
    cpolys = [clip(poly, [
        [1, 0, 0], [0, 1, 0], [-1, 0, clip_size[0]], [0, -1, clip_size[1]],
    ]) for poly in tpolys]
    # Convert from homogeneous coordinates
    return [poly[:, :2] / poly[:, 2:] for poly in cpolys if len(poly) > 2]

def _poly_area(poly):
    """Absolute area of a simple polygon (Nx2) via the shoelace formula."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def region_is_degenerate(poly, image_area, min_area_frac, min_fill_ratio):
    """True when a projected coverage polygon is too small or too warped to be
    a real overlap region.

    A well-conditioned homography maps a source frame's rectangle to a large,
    near-convex quad that fills most of its bounding box.  A near-singular /
    badly-registered homography instead collapses the whole frame into a tiny
    thin sliver (small area, low bbox fill).  Those slivers are meaningless as
    "already observed" regions, so drop them.  Both checks are skipped when
    their threshold is <= 0."""
    if len(poly) < 3:
        return True
    area = _poly_area(poly)
    if min_area_frac > 0 and image_area > 0 and area < min_area_frac * image_area:
        return True
    if min_fill_ratio > 0:
        w = poly[:, 0].max() - poly[:, 0].min()
        h = poly[:, 1].max() - poly[:, 1].min()
        bbox_area = w * h
        if bbox_area > 0 and area / bbox_area < min_fill_ratio:
            return True
    return False

def suppression_polys(suppression_homogs_and_sizes, sizes,
                      min_area_frac=0.0, min_fill_ratio=0.0):
    """Per camera, the suppression-region polygons paired with the filename of
    the source frame each came from: list[list[(poly, source_name)]].

    Degenerate projections (thin/tiny slivers from bad homographies) are
    dropped here, before merging, so they cannot corrupt a merged union."""
    def size_to_poly(size):
        w, h = size
        return [[0, 0], [0, h], [w, h], [w, 0]]
    return [[
        (r, name)
        for h, s, name in zip(homogs, src_sizes, names)
        for r in transform_poly_to_polys(size_to_poly(s), np.linalg.inv(h), size)
        if not region_is_degenerate(r, float(size[0]) * float(size[1]),
                                    min_area_frac, min_fill_ratio)
    ] for (homogs, src_sizes, names), size
        in zip(suppression_homogs_and_sizes, sizes)]

def wrap_poly(poly, class_, source_name=None, merged_count=0):
    result = DetectedObject(
        bbox=BoundingBoxD(*poly.min(0), *poly.max(0)),
        classifications=DetectedObjectType(class_, 1),
    )
    result.set_flattened_polygon(poly.reshape(-1))
    if source_name:
        # Record which source frame's field of view produced this region, so
        # downstream (e.g. DIVE) can trace a suppression region to its image.
        result.add_note(':source_image=' + os.path.basename(str(source_name)))
    if merged_count:
        # This region is the union of several overlapping source regions (see
        # max_overlap_suppr_regions).
        result.add_note(':merged_regions=' + str(merged_count))
    return result


def _polys_overlap(a, b):
    """True when convex polygons a and b (N,2) intersect (shapely when
    available, else image_kernels.intersect_convex)."""
    try:
        from shapely.geometry import Polygon
        return Polygon(a).intersects(Polygon(b))
    except ImportError:
        from viame import image_kernels
        area, _ = image_kernels.intersect_convex(
            np.ascontiguousarray(a, dtype=np.float64),
            np.ascontiguousarray(b, dtype=np.float64))
        return area > 0


def _union_poly(polys):
    """Single polygon covering the union of overlapping polygons: the union's
    exterior ring via shapely (holes are dropped - the flattened-polygon
    representation cannot carry them), else the convex hull."""
    try:
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        u = unary_union([Polygon(p) for p in polys])
        if u.geom_type == 'MultiPolygon':   # numeric slivers: take largest
            u = max(u.geoms, key=lambda g: g.area)
        pts = np.array(u.exterior.coords[:-1])
    except ImportError:
        from viame import image_kernels
        pts = np.asarray(image_kernels.convex_hull(
            np.ascontiguousarray(np.concatenate(polys),
                                 dtype=np.float64))).reshape(-1, 2)
    return np.clip(pts, 0, None)


def merge_overlapping_suppression_polys(polys, max_regions):
    """Reduce clutter on frames covered by many past frames: when one frame
    carries more than ``max_regions`` suppression regions, merge each group of
    mutually-overlapping regions into a single union polygon (disjoint groups
    stay separate regions). ``polys`` is [(poly, source_name)]; returns
    [(poly, source_name, merged_count)] with merged_count 0 for untouched
    regions. ``max_regions`` <= 0 disables merging."""
    if max_regions <= 0 or len(polys) <= max_regions:
        return [(p, name, 0) for p, name in polys]
    # overlap-connected components via union-find
    parent = list(range(len(polys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if find(i) != find(j) and _polys_overlap(polys[i][0], polys[j][0]):
                parent[find(j)] = find(i)
    groups = {}
    for i in range(len(polys)):
        groups.setdefault(find(i), []).append(i)
    out = []
    for members in groups.values():
        if len(members) == 1:
            p, name = polys[members[0]]
            out.append((p, name, 0))
        else:
            out.append((_union_poly([polys[k][0] for k in members]),
                        None, len(members)))
    return out

@Transformer.decorate
def find_prev_suppression_homogs_and_sizes():
    """Get suppressing frames from the previous timestep

    Only cameras with the same or an adjacent index are used to
    suppress a given camera.

    The .step call expects parameters two parameters, multihomog and
    sizes, and returns a value suitable for supplying as
    arg_suppress_boxes's suppression_homogs_and_sizes argument.

    """
    prev_multihomog = prev_sizes = prev_names = None
    output = None
    while True:
        multihomog, sizes, names = yield output
        if prev_multihomog is None or multihomog.to_id != prev_multihomog.to_id:
            output = len(multihomog) * [zero_homog_and_size]
        else:
            output = [
                (to_prev[s], prev_sizes[s], prev_names[s])
                for cam, to_prev in enumerate(diff_homogs(
                        multihomog.homogs, prev_multihomog.homogs,
                ))
                for s in [np.s_[max(0, cam - 1)
                                : min(cam + 2, len(prev_multihomog))]]
            ]
        prev_multihomog, prev_sizes, prev_names = multihomog, sizes, names

@Transformer.decorate
def find_all_suppression_homogs_and_sizes():
    frames_by_ref = {}
    output = None
    while True:
        multihomog, sizes, names = yield output
        try:
            prev_homogs, prev_sizes, prev_names = frames_by_ref[multihomog.to_id]
        except KeyError:
            prev_homogs = []
            prev_sizes, prev_names = zero_homog_and_size[1], zero_homog_and_size[2]
            output = len(multihomog) * [zero_homog_and_size]
        else:
            output = [(
                to_prev, prev_sizes, prev_names,
            ) for to_prev in diff_homogs(multihomog.homogs, prev_homogs)]
        prev_homogs.extend(multihomog.homogs)
        prev_sizes = np.concatenate([prev_sizes, sizes])
        prev_names = np.concatenate([prev_names, names])
        frames_by_ref[multihomog.to_id] = prev_homogs, prev_sizes, prev_names

@Transformer.decorate
def suppress(suppression_poly_class=None, *, past_frames,
             remove_suppressed=False, boundary_threshold=1.0,
             boundary_exclude=True,
             max_overlapping_regions=5, full_homogs=None,
             min_region_area_frac=0.0, min_region_fill_ratio=0.0,
             height_model=None, fuse_view_scores=False,
             fuse_count_threshold=0.3, fuse_low_threshold=0.1,
             fuse_radius=100.0, fuse_method='mean',
             fuse_needs_height=False, best_view_attribute='best_view',
             link_sightings_radius=0.0, sighting_attribute='sighting_id'):
    if past_frames == 'prev_neighbors':
        fshs = find_prev_suppression_homogs_and_sizes()
    elif past_frames == 'all':
        fshs = find_all_suppression_homogs_and_sizes()
    else:
        raise ValueError("Invalid value for past_frames")
    output = None
    seen_detections = {}  # source image name -> (centres, scores)
    seen_sightings = {}  # source image name -> (centres, sighting ids)
    next_sighting = 1
    warned_unnamed = False
    warned_unrefined = False
    while True:
        dhss, = yield output
        do_sets, homogs, sizes, names = zip(*dhss)
        sizes = np.array(sizes)
        names = np.array(names, dtype=object)
        multihomog = MultiHomographyF2F.from_homographyf2fs(map(wrap_F2FHomography, homogs))
        do_lists = list(map(to_DetectedObject_list, do_sets))
        prev_shs = fshs.step(multihomog, sizes, names)
        curr_shs = get_self_suppression_homogs_and_sizes(multihomog, sizes, names)
        shs = concat_suppression_homogs_and_sizes(prev_shs, curr_shs)
        hm = height_model() if height_model is not None else None
        mapped = inside = None
        if hm is not None or fuse_view_scores or link_sightings_radius > 0:
            # Detection centres in every suppressing frame, through the
            # terrain height where the registration exported it
            centres = [
                np.array([get_DetectedObject_bbox(do).center for do in dos],
                         dtype=float).reshape(-1, 2)
                for dos in do_lists]
            mapped = [
                map_points_to_frames(c, multihomog.homogs[cam].matrix,
                                     names[cam], sh[0], sh[2], hm)
                for cam, (c, sh) in enumerate(zip(centres, shs))]
            inside = [points_in_frames(m, sh[1])
                      for m, sh in zip(mapped, shs)]
        if remove_suppressed:
            # Historical behavior: drop detections whose center lies in a
            # suppressing frame.  Off by default now that display-time
            # suppression is handled in DIVE via the emitted regions.
            if hm is not None:
                keep_its = [list(~ins.any(0)) for ins in inside]
            else:
                boxes = (map(get_DetectedObject_bbox, dos) for dos in do_lists)
                keep_its = arg_suppress_boxes(boxes, shs)
        else:
            keep_its = [[True] * len(dos) for dos in do_lists]
        if fuse_view_scores and fuse_needs_height and hm is None:
            # A height file was asked for and the registration wrote none:
            # the placement was not refined.  Fusing on it counts animals
            # twice (up to 10% on the 2024 rig sites).
            if not warned_unrefined:
                logger.warning(
                    'fuse_view_scores is off for this run: height_file is'
                    ' missing, so the registration was not refined')
                warned_unrefined = True
        elif fuse_view_scores:
            scores = [np.array([do.confidence for do in dos], dtype=float)
                      for dos in do_lists]
            if all(names):
                # This timestep first: cameras of one trigger suppress each
                # other
                for name, c, sc in zip(names, centres, scores):
                    seen_detections[os.path.basename(str(name))] = (c, sc)
                for cam, dos in enumerate(do_lists):
                    best = best_view_detections(
                        scores[cam], mapped[cam], inside[cam], shs[cam][2],
                        seen_detections,
                        count_threshold=fuse_count_threshold,
                        low_threshold=fuse_low_threshold, radius=fuse_radius,
                        method=fuse_method)
                    note = ':' + best_view_attribute + '=true'
                    for i in np.flatnonzero(best):
                        if note not in dos[i].notes:
                            dos[i].add_note(note)
                        keep_its[cam][i] = True
            elif not warned_unnamed:
                logger.warning(
                    'fuse_view_scores needs the file_name ports connected;'
                    ' it is off for this run')
                warned_unnamed = True
        if link_sightings_radius > 0:
            if all(names):
                # Centre camera outwards: the cameras of one trigger suppress
                # each other in that direction, so an outer camera finds the
                # inner camera's ids already assigned
                middle = len(do_lists) // 2
                sight_scores = [
                    np.array([do.confidence for do in dos], dtype=float)
                    for dos in do_lists]
                for cam in sorted(range(len(do_lists)),
                                  key=lambda c: (abs(c - middle), c)):
                    dos = do_lists[cam]
                    ids, offsets, next_sighting = link_sightings(
                        mapped[cam], inside[cam], shs[cam][2],
                        seen_sightings, next_sighting, link_sightings_radius,
                        scores=sight_scores[cam],
                        strong_score=fuse_count_threshold)
                    seen_sightings[os.path.basename(str(names[cam]))] = (
                        centres[cam], ids, sight_scores[cam])
                    for do, sid, offset in zip(dos, ids, offsets):
                        do.add_note(':%s=%d' % (sighting_attribute, sid))
                        if np.isfinite(offset):
                            do.add_note(':sighting_offset=%.1f' % offset)
            elif not warned_unnamed:
                logger.warning(
                    'link_sightings_radius needs the file_name ports'
                    ' connected; it is off for this run')
                warned_unnamed = True
        if suppression_poly_class is not None and boundary_threshold >= 0:
            # Detections cut off by the image boundary where another frame
            # covers that boundary are flagged with a detection attribute
            # named after the suppression class.  Coverage by any related
            # frame counts, so pair current-timestep cameras in both
            # directions, not just the suppression direction.
            all_curr_shs = get_all_other_current_homogs_and_sizes(
                multihomog, sizes, names)
            boundary_shs = concat_suppression_homogs_and_sizes(
                prev_shs, all_curr_shs)
            fh = full_homogs() if full_homogs is not None else None
            if fh:
                # The registration is a whole-survey batch, so the exported
                # map holds EVERY frame's homography - including future ones
                # a streaming process has not yet seen. Use it as the
                # boundary-check candidate set (it is a superset of past +
                # current cameras), so a detection cut off at the leading
                # edge is flagged when a FUTURE frame covers it. Frame sizes
                # are taken from the current frame of each camera (constant
                # per camera on these surveys).
                boundary_shs = []
                for cam in range(len(multihomog)):
                    self_name = os.path.basename(str(names[cam] or ''))
                    H_cam = multihomog.homogs[cam].matrix
                    hs, nm = [], []
                    for name, H_o in fh.items():
                        if name == self_name:
                            continue
                        try:
                            hs.append(np.linalg.inv(H_o) @ H_cam)
                        except np.linalg.LinAlgError:
                            continue
                        nm.append(name)
                    if hs:
                        boundary_shs.append((
                            np.stack(hs),
                            np.tile(sizes[cam], (len(hs), 1)),
                            np.array(nm, dtype=object)))
                    else:
                        boundary_shs.append(zero_homog_and_size)
            mark_boundary_suppressed(do_lists, sizes, boundary_shs,
                                     boundary_threshold,
                                     suppression_poly_class,
                                     exclude=boundary_exclude)
        if suppression_poly_class is None:
            poly_dets = [()] * len(do_lists)
        else:
            def n(p):
                # Normalize poly.  This works around DIVE issue #993
                # (https://github.com/Kitware/dive/issues/993)
                assert (p >= 0).all()
                return np.where(p, p, 0)  # Replace -0 with 0
            poly_dets = (
                (wrap_poly(n(p), suppression_poly_class, name, merged)
                 for p, name, merged in merge_overlapping_suppression_polys(
                     ps, max_overlapping_regions)
                 # Defense in depth: drop any merged union still too small (the
                 # source-level filter already removes slivers pre-merge; fill
                 # is not re-checked because a union may legitimately be concave).
                 if not region_is_degenerate(
                     p, float(size[0]) * float(size[1]),
                     min_region_area_frac, 0.0))
                for ps, size in zip(
                    suppression_polys(shs, sizes,
                                      min_region_area_frac,
                                      min_region_fill_ratio),
                    sizes)
            )
        output = [
            DetectedObjectSet([*(do for k, do in zip(keep, dos) if k), *pd])
            for keep, dos, pd in zip(keep_its, do_lists, poly_dets)
        ]

class MulticamHomogDetSuppressor(ViameProcess):
    def __init__(self, config):
        ViameProcess.__init__(self, config)

        add_declare_config(self, 'n_input', '2', 'Number of inputs')
        add_declare_config(self, 'suppression_poly_class', '',
                           'If not empty, include polygons indicating the'
                           ' suppressed area with this class')
        add_declare_config(self, 'past_frames', 'prev_neighbors', (
            'Which past frames to use for suppression.  Valid values are'
            ' "prev_neighbors" (previous frame and same and neighboring'
            ' cameras only; this is the default) and "all" (all past frames'
            ' and cameras)'
        ))
        add_declare_config(self, 'remove_suppressed', 'false', (
            'If true, remove detections whose center lies in a suppressing'
            ' frame from the output (the historical behavior).  Off by'
            ' default: suppressed detections are left in the output and'
            ' hidden at display time (e.g. by DIVE) using the emitted'
            ' suppression regions'
        ))
        add_declare_config(self, 'boundary_threshold', '1.0', (
            'A detection whose polygon (or bounding box, if it has no'
            ' polygon) comes within this many pixels of the image boundary'
            ' is considered cut off by it.  If another frame covers that'
            ' boundary area, the detection is marked with a detection'
            ' attribute named after suppression_poly_class (set to true).'
            ' Negative disables the check'
        ))
        add_declare_config(self, 'boundary_exclude', 'true', (
            'If true (the historical behavior), a detection cut off by the'
            ' image boundary where another frame covers that boundary gets'
            ' the suppression attribute and is left out of the counts.  If'
            ' false it only gets the source_image link to its best other'
            ' view and stays counted; this avoids counting an animal zero'
            ' times when its full view is suppressed by the region rule'
        ))
        add_declare_config(self, 'full_homogs_file', '', (
            'Optional path to the registration node\'s export_homogs npz'
            ' (basename -> 3x3 map of EVERY frame). When set, the boundary-'
            ' cutoff check considers all frames - including FUTURE ones -'
            ' so a detection cut off at the leading edge is flagged (and'
            ' source_image-linked) when a later frame covers it. The file is'
            ' loaded lazily on first use; registration writes it during its'
            ' first step, which precedes this process\'s first step'
        ))
        add_declare_config(self, 'height_file', '', (
            'Optional path to the registration node\'s export_height npz.'
            ' When set, detection centres are mapped into the other frames'
            ' through the terrain height under them instead of through one'
            ' flat mapping per image, for remove_suppressed and for'
            ' fuse_view_scores.  The emitted suppression regions stay the'
            ' flat footprints.  Loaded lazily, like full_homogs_file.  On'
            ' four flat 2024 rig sites this did not improve the counts'
            ' (96.8% -> 96.5% of animals counted once); it is meant for'
            ' sites with real relief.  The registration writes the file'
            ' only for a refined placement (global_refine or method=sfm);'
            ' when this is set and the file is missing, fuse_view_scores is'
            ' skipped, because fusing on an unrefined placement counts'
            ' animals twice'
        ))
        add_declare_config(self, 'fuse_view_scores', 'false', (
            'If true, a detection covered by an earlier frame is still'
            ' counted here when the earlier frame holds a detection of the'
            ' same spot scoring below fuse_count_threshold (so the animal is'
            ' not counted there), none at or above it, and the mean of the'
            ' two scores reaches fuse_count_threshold.  Such detections get'
            ' a best_view attribute (set to true) and, with'
            ' remove_suppressed, are kept.  Needs the file_name ports and'
            ' detections passed in below the counting threshold'
        ))
        add_declare_config(self, 'link_sightings_radius', '0', (
            'If above 0, every detection gets a sighting_id attribute shared'
            ' by the detections of the same animal in other frames and'
            ' cameras: a detection takes the id of the nearest earlier'
            ' detection within this many pixels of where it maps (each id at'
            ' most once per image; pairs scoring at least fuse_count_threshold'
            ' first), or a new id.  A linked detection also'
            ' gets sighting_offset, that distance in pixels.  Nothing is'
            ' suppressed or kept because of it; the ids let a reviewer see'
            ' every view of one animal together.  Uses height_file when'
            ' set.  Needs the file_name ports'
        ))
        add_declare_config(self, 'fuse_method', 'mean', (
            '"mean": the mean of the two scores must reach'
            ' fuse_count_threshold.  "max": the better score decides, so any'
            ' earlier detection of the spot from fuse_low_threshold up lets'
            ' the animal be counted here.'))
        add_declare_config(self, 'fuse_count_threshold', '0.3', (
            'Detection score at which detections are counted downstream,'
            ' for fuse_view_scores'
        ))
        add_declare_config(self, 'fuse_low_threshold', '0.1', (
            'Lowest score of an earlier detection that can confirm a later'
            ' one, for fuse_view_scores'
        ))
        add_declare_config(self, 'fuse_radius', '100', (
            'Pixels within which an earlier detection counts as the same'
            ' spot, for fuse_view_scores.  Small values duplicate animals:'
            ' an earlier detection further off than this is not seen'
        ))
        add_declare_config(self, 'max_overlap_suppr_regions', '5', (
            'When a frame carries more than this many suppression regions,'
            ' each group of mutually-overlapping regions is merged into a'
            ' single Suppression detection whose polygon is their union'
            ' (disjoint groups stay separate; the merged detection carries a'
            ' merged_regions attribute with the source count). Keeps frames'
            ' covered by many past frames (past_frames=all) readable.'
            ' 0 or negative disables merging'
        ))
        add_declare_config(self, 'min_suppr_region_area_frac', '0.001', (
            'Drop suppression regions whose area is smaller than this fraction'
            ' of the frame area. A well-registered overlap covers a sizable'
            ' chunk of the frame; a near-singular homography collapses a source'
            ' frame into a tiny sliver. Removes those bogus slivers. 0 disables'
        ))
        add_declare_config(self, 'min_suppr_region_fill_ratio', '0.15', (
            'Drop suppression regions whose area fills less than this fraction'
            ' of their bounding box (a thin, warped sliver). Real overlap'
            ' projections are near-convex and fill most of their box; bad'
            ' homographies produce thin diagonal slivers. 0 disables'
        ))

        optional = process.PortFlags()
        required = process.PortFlags()
        required.add(self.flag_required)

        # XXX work around insufficient wrapping
        self._n_input = int(self.config_value('n_input'))
        for i in range(1, self._n_input + 1):
            add_declare_input_port(self, 'det_objs_' + str(i), 'detected_object_set',
                                   required, 'Input detected object set #' + str(i))
            add_declare_input_port(self, 'homog' + str(i), 'homography_src_to_ref',
                                   required, 'Input homography (source-to-ref) #' + str(i))
            add_declare_input_port(self, 'image' + str(i), 'image', required,
                                   'Input image #' + str(i))
            add_declare_input_port(self, 'file_name' + str(i), 'file_name',
                                   optional, 'Input image path #' + str(i)
                                   + ' (source_image attribute on regions)')
            add_declare_output_port(self, 'det_objs_' + str(i), 'detected_object_set',
                                    optional, 'Output detected object set #' + str(i))

    def _configure(self):
        # XXX actually use this
        self._n_input = int(self.config_value('n_input'))
        spc = self.config_value('suppression_poly_class') or None
        pf = self.config_value('past_frames')
        rs = self.config_value('remove_suppressed').lower() in (
            'true', '1', 'yes', 'on')
        bt = float(self.config_value('boundary_threshold'))
        be = self.config_value('boundary_exclude').lower() in (
            'true', '1', 'yes', 'on')
        try:
            mor = int(self.config_value('max_overlap_suppr_regions'))
        except (TypeError, ValueError):
            mor = 5
        try:
            min_af = float(self.config_value('min_suppr_region_area_frac'))
        except (TypeError, ValueError):
            min_af = 0.001
        try:
            min_fr = float(self.config_value('min_suppr_region_fill_ratio'))
        except (TypeError, ValueError):
            min_fr = 0.15
        fhf = self.config_value('full_homogs_file') or None
        self._full_homogs_cache = None

        def _load_full_homogs(_self=self, _path=fhf):
            if _path is None:
                return None
            if _self._full_homogs_cache is None:
                if not os.path.exists(_path):
                    return None
                try:
                    with np.load(_path) as z:
                        _self._full_homogs_cache = {
                            n: z[n] for n in z.files}
                except (OSError, ValueError):
                    return None
            return _self._full_homogs_cache

        hf = self.config_value('height_file') or None
        self._height_cache = None

        def _load_height(_self=self, _path=hf):
            if _path is None:
                return None
            if _self._height_cache is None:
                if not os.path.exists(_path):
                    return None
                try:
                    _self._height_cache = HeightModel(_path)
                except (OSError, ValueError, KeyError):
                    return None
            return _self._height_cache

        fuse = self.config_value('fuse_view_scores').lower() in (
            'true', '1', 'yes', 'on')

        self._suppressor = suppress(spc, past_frames=pf, remove_suppressed=rs,
                                    boundary_threshold=bt,
                                    boundary_exclude=be,
                                    max_overlapping_regions=mor,
                                    full_homogs=_load_full_homogs,
                                    min_region_area_frac=min_af,
                                    min_region_fill_ratio=min_fr,
                                    height_model=_load_height if hf else None,
                                    fuse_view_scores=fuse,
                                    fuse_count_threshold=float(
                                        self.config_value('fuse_count_threshold')),
                                    fuse_low_threshold=float(
                                        self.config_value('fuse_low_threshold')),
                                    fuse_radius=float(
                                        self.config_value('fuse_radius')),
                                    fuse_method=self.config_value(
                                        'fuse_method').strip().lower(),
                                    fuse_needs_height=hf is not None,
                                    link_sightings_radius=float(
                                        self.config_value('link_sightings_radius')))
        # Determined on the first step (edges are present by then): which
        # optional file_name ports are wired, for the source_image attribute.
        self._fn_connected = None
        self._base_configure()

    def _step(self):
        def get_image_size(im):
            return im.width(), im.height()
        if self._fn_connected is None:
            self._fn_connected = [
                self.has_input_port_edge_using_trait('file_name' + str(i))
                for i in range(1, self._n_input + 1)]
        entries = []
        for i in range(1, self._n_input + 1):
            name = (self.grab_input_using_trait('file_name' + str(i))
                    if self._fn_connected[i - 1] else '')
            entries.append((
                self.grab_input_using_trait('det_objs_' + str(i)),
                self.grab_input_using_trait('homog' + str(i)),
                get_image_size(self.grab_input_using_trait('image' + str(i))),
                name,
            ))
        dos_list = self._suppressor.step(entries)
        for i, dos in enumerate(dos_list, 1):
            self.push_to_port_using_trait('det_objs_' + str(i), dos)
        self._base_step()

def __sprokit_register__():
    from viame.pipeline import process_factory
    module_name = 'python:viame.python.MulticamHomogDetSuppressor'
    if process_factory.is_process_module_loaded(module_name):
        return
    process_factory.add_process(
        'multicam_homog_det_suppressor',
        'Multi-camera homography-based detection suppressor',
        MulticamHomogDetSuppressor,
    )
    process_factory.mark_process_module_as_loaded(module_name)
