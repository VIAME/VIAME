# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Survey placements and a terrain-height model from structure from motion.

For imagery taken low over ground with real relief (drone surveys of rocky
haul-outs) one flat mapping per image is far off whatever is done to it: the
parallax between two frames is a large part of their baseline.  Structure
from motion recovers the camera of every image and the 3-D position of the
points they share, and from those this module derives what the rest of the
registration code already consumes:

- per image, the homography from its pixels to a reference plane fitted
  through the scene (east/north metres when GPS is available), and
- per image, a coarse grid of ``h / (H - h)``, the height of the ground
  under each grid cell over the camera's height above it, with the camera's
  ground position.

With those a pixel x of image A maps into image B as

    H_B^-1( H_A(x) + grid_A(x) * (camera_A - camera_B) )

which is the model written by the joint refinement (``export_height``) and
read by the detection suppressor (``height_file``).  Here the grid comes from
triangulated points and not from the residuals of a flat fit.

Needs pycolmap (VIAME_ENABLE_COLMAP).
"""

import os
import shutil
import time

import numpy as np


class SfmOptions:
    def __init__(self, **kw):
        self.max_image_size = 3200       # longest side used for features
        self.exhaustive_below = 120      # images; above, sequential + spatial
        self.sequential_overlap = 10
        self.spatial_distance_m = 150.0
        self.spatial_neighbors = 24
        self.init_min_tri_angle = 4.0
        self.cell_px = 216               # height grid cell, full-res pixels
        self.min_samples = 3             # points per grid cell
        self.height_range = (-0.6, 3.0)  # h / (H - h) accepted
        self.gps_ransac_m = 25.0
        self.keep_work = False
        self.verbose = True
        for k, v in kw.items():
            if not hasattr(self, k):
                raise TypeError('unknown sfm option %r' % k)
            setattr(self, k, v)


def unavailable():
    """None when structure from motion can be run, else the reason."""
    try:
        import pycolmap                                 # noqa: F401
    except Exception as e:
        return 'pycolmap not importable (%s)' % e
    return None


def _plane(points):
    """Robust plane through a point cloud: (origin, ex, ey, normal)."""
    pts = np.asarray(points, dtype=np.float64)
    keep = np.ones(len(pts), dtype=bool)
    for _ in range(3):
        p = pts[keep]
        c = p.mean(axis=0)
        _u, _s, vt = np.linalg.svd(p - c, full_matrices=False)
        d = np.abs((pts - c) @ vt[2])
        keep = d <= max(3.0 * np.median(d[keep]), 1e-6)
    return c, vt[0], vt[1], vt[2]


def _similarity_2d(src, dst):
    """Least-squares similarity src -> dst (N x 2), either handedness.
    Returns (3x3, median residual)."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    s0, d0 = src - cs, dst - cd
    best = None
    for chir in (1.0, -1.0):
        s = s0 * np.array([1.0, chir])
        den = (s ** 2).sum()
        if den <= 0:
            continue
        a = (d0[:, 0] * s[:, 0] + d0[:, 1] * s[:, 1]).sum() / den
        b = (d0[:, 1] * s[:, 0] - d0[:, 0] * s[:, 1]).sum() / den
        M = np.array([[a, -b], [b, a]]) @ np.diag([1.0, chir])
        res = float(np.median(np.linalg.norm(s0 @ M.T + cd - dst, axis=1)))
        if best is None or res < best[1]:
            best = (M, res)
    if best is None:
        return None, float('inf')
    T = np.eye(3)
    T[:2, :2] = best[0]
    T[:2, 2] = cd - best[0] @ cs
    return T, best[1]


def _pose(image):
    """(R world->camera, camera centre in the world)."""
    cfw = image.cam_from_world()
    R = np.asarray(cfw.rotation.matrix())
    return R, -R.T @ np.asarray(cfw.translation)


def _pixels_to_plane(image, camera, plane, w, h):
    """3x3 homography image pixels -> plane coordinates, fitted over a grid
    of pixels cast onto the plane (so lens distortion is averaged over the
    image, not taken from the corners alone).  None when the plane is behind
    the camera or seen at a grazing angle."""
    from viame.utilities import geometry
    origin, ex, ey, normal = plane
    R, C = _pose(image)
    xs = np.linspace(0, w - 1, 7)
    ys = np.linspace(0, h - 1, 5)
    px, pl = [], []
    for y in ys:
        for x in xs:
            ray = camera.cam_from_img(np.array([x, y], dtype=np.float64))
            if ray is None:
                return None
            d = R.T @ np.array([ray[0], ray[1], 1.0])
            den = d @ normal
            if abs(den) < 1e-9:
                return None
            s = ((origin - C) @ normal) / den
            if s <= 0:
                return None
            X = C + s * d
            px.append([x, y])
            pl.append([(X - origin) @ ex, (X - origin) @ ey])
    # every point, no RANSAC: cv2.findHomography with method 0, less its
    # final Levenberg-Marquardt polish, which a smooth 35-point grid
    # barely moves
    try:
        return geometry.fit_homography(np.array(px), np.array(pl))
    except np.linalg.LinAlgError:
        return None


def _height_grid(image, rec, plane, cam_height, w, h, opts):
    """Grid of h / (H - h) over one image from the 3-D points it observes,
    or None with too few of them."""
    from viame import image_kernels
    origin, _ex, _ey, normal = plane
    xy, g = [], []
    for p2 in image.points2D:
        if not p2.has_point3D():
            continue
        X = rec.points3D[p2.point3D_id].xyz
        hgt = float((X - origin) @ normal)
        den = cam_height - hgt
        if den <= 1e-6:
            continue
        v = hgt / den
        if opts.height_range[0] < v < opts.height_range[1]:
            xy.append(p2.xy)
            g.append(v)
    if len(g) < 12:
        return None
    xy = np.array(xy)
    g = np.array(g)
    cell = opts.cell_px
    nx, ny = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    gx = np.clip((xy[:, 0] / cell).astype(int), 0, nx - 1)
    gy = np.clip((xy[:, 1] / cell).astype(int), 0, ny - 1)
    flat = gy * nx + gx
    order = np.argsort(flat, kind='stable')
    grid = np.full(ny * nx, np.nan)
    cells, start, counts = np.unique(flat[order], return_index=True,
                                     return_counts=True)
    for c, s0, n in zip(cells, start, counts):
        if n >= opts.min_samples:
            grid[c] = np.median(g[order[s0:s0 + n]])
    grid = grid.reshape(ny, nx)
    known = ~np.isnan(grid)
    if known.sum() < 6:
        return None
    yy, xx = np.nonzero(known)
    for y, x in zip(*np.nonzero(~known)):         # nearest measured cell
        n = int(np.argmin((yy - y) ** 2 + (xx - x) ** 2))
        grid[y, x] = grid[yy[n], xx[n]]
    return image_kernels.median_blur(grid.astype(np.float32), 3)


def sfm_placements(site_folder, flight_logs=None, images=None, work_dir=None,
                   opts=None):
    """Run structure from motion on one site.

    Returns (placements, height): placements {rel: info} like
    prior_coverage_opencv.compute_frame_homographies ('H' is None for an
    image structure from motion could not register), and height {'cell_px',
    'grids' {rel: grid}, 'camera_xy' {rel: (east, north)}}.

    The reference is local east/north metres when at least three registered
    images have a GPS fix, else the units of the reconstruction.
    """
    import pycolmap
    from viame.measurement import survey_metadata as smd

    opts = opts or SfmOptions()
    say = (lambda m: print('    sfm: ' + m, flush=True)) if opts.verbose \
        else (lambda m: None)
    t0 = time.time()
    records, cams = smd.build_image_records(
        site_folder, flight_logs=flight_logs, read_exif=True,
        image_list=images, verbose=False)

    own_work = work_dir is None
    if own_work:
        import tempfile
        work_dir = tempfile.mkdtemp(prefix='viame_sfm_')
    os.makedirs(work_dir, exist_ok=True)
    img_root = os.path.join(work_dir, 'images')
    if os.path.isdir(img_root):
        shutil.rmtree(img_root)

    # One folder per camera, so that each gets its own intrinsics.  Links,
    # not copies: these are large images.
    name_of, rel_of = {}, {}
    for cam, rels in cams.items():
        cam_dir = os.path.join(img_root, cam or 'MONO')
        os.makedirs(cam_dir, exist_ok=True)
        for n, rel in enumerate(rels):
            nm = '%s/%06d%s' % (cam or 'MONO', n,
                                os.path.splitext(rel)[1].lower() or '.jpg')
            src = os.path.realpath(os.path.join(site_folder, rel))
            dst = os.path.join(img_root, nm)
            try:
                os.symlink(src, dst)
            except OSError:
                shutil.copy2(src, dst)
            name_of[rel] = nm
            rel_of[nm] = rel
    n_img = len(name_of)

    db_path = os.path.join(work_dir, 'database.db')
    if os.path.exists(db_path):
        os.remove(db_path)
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = int(opts.max_image_size)
    say('features for %d images' % n_img)
    pycolmap.extract_features(
        db_path, img_root, camera_mode=pycolmap.CameraMode.PER_FOLDER,
        extraction_options=extraction)

    # GPS as pose priors: pairs images for matching and keeps the bundle
    # adjustment metric
    n_prior = 0
    try:
        db = pycolmap.Database.open(db_path)
        db.clear_pose_priors()
        cov = np.diag([20.0 ** 2, 20.0 ** 2, 30.0 ** 2])
        for rel, nm in name_of.items():
            meta = records.get(rel, {})
            if meta.get('lat') is None:
                continue
            try:
                im = db.read_image_with_name(nm)
            except Exception:
                continue
            prior = pycolmap.PosePrior()
            prior.corr_data_id = pycolmap.data_t(
                sensor_id=pycolmap.sensor_t(
                    type=pycolmap.SensorType.CAMERA, id=im.camera_id),
                id=im.image_id)
            prior.position = np.array(
                [meta['lat'], meta['lon'], meta.get('alt_agl') or 0.0])
            prior.position_covariance = cov
            prior.coordinate_system = pycolmap.PosePriorCoordinateSystem.WGS84
            db.write_pose_prior(prior)
            n_prior += 1
        db.close()
    except Exception as e:
        say('GPS priors not written (%s)' % e)
        n_prior = 0

    if n_img <= opts.exhaustive_below:
        say('matching every pair')
        pycolmap.match_exhaustive(db_path)
    else:
        say('matching neighbours in sequence%s'
            % (' and by GPS distance' if n_prior >= 4 else ''))
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = int(opts.sequential_overlap)
        pairing.quadratic_overlap = True
        pycolmap.match_sequential(db_path, pairing_options=pairing)
        if n_prior >= 4:
            try:
                spatial = pycolmap.SpatialPairingOptions()
                spatial.max_distance = float(opts.spatial_distance_m)
                spatial.max_num_neighbors = int(opts.spatial_neighbors)
                spatial.ignore_z = True
                pycolmap.match_spatial(db_path, pairing_options=spatial)
            except (RuntimeError, ValueError) as e:
                say('GPS-distance matching unavailable (%s)' % e)

    sparse = os.path.join(work_dir, 'sparse')
    os.makedirs(sparse, exist_ok=True)
    popts = pycolmap.IncrementalPipelineOptions()
    if n_prior >= 4:
        popts.use_prior_position = True
        popts.use_robust_loss_on_prior_position = True
    popts.mapper.init_min_tri_angle = float(opts.init_min_tri_angle)
    popts.mapper.abs_pose_min_num_inliers = 15
    say('mapping')
    recs = pycolmap.incremental_mapping(db_path, img_root, sparse,
                                        options=popts)

    out = {}
    for cam, rels in cams.items():
        for n, rel in enumerate(rels):
            meta = records.get(rel, {})
            info = smd.parse_image_filename(rel)
            fr = info.get('frame')
            out[rel] = {'H': None, 'cam': cam,
                        'frame': meta.get('frame', fr if fr is not None else n),
                        'timestep': fr if fr is not None else n,
                        'width': meta.get('width'),
                        'height': meta.get('height'), 'is_water': False}
    height = {'cell_px': int(opts.cell_px), 'grids': {}, 'camera_xy': {}}
    if not recs:
        say('no reconstruction')
        if own_work and not opts.keep_work:
            shutil.rmtree(work_dir, ignore_errors=True)
        return out, height
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    say('%d/%d images registered, %d points [%.0f s]'
        % (rec.num_reg_images(), n_img, rec.num_points3D(),
           time.time() - t0))

    # metric east/north/up from the GPS track
    to_enu = None
    fixes = [(rel, records[rel]) for rel in name_of
             if records.get(rel, {}).get('lat') is not None]
    if len(fixes) >= 3:
        to_enu = smd.make_enu(fixes[0][1]['lat'], fixes[0][1]['lon'])
        try:
            ransac = pycolmap.RANSACOptions()
            ransac.max_error = float(opts.gps_ransac_m)
            locs = np.array([[*to_enu(m['lat'], m['lon']),
                              m.get('alt_agl') or 0.0] for _r, m in fixes])
            sim = pycolmap.align_reconstruction_to_locations(
                rec, [name_of[r] for r, _m in fixes], locs, 3, ransac)
            if sim is not None:
                rec.transform(sim)
        except (RuntimeError, ValueError) as e:
            say('GPS alignment failed (%s)' % e)

    pts = np.array([p.xyz for p in rec.points3D.values()])
    if len(pts) < 20:
        say('too few points for a surface')
        return out, height
    origin, ex, ey, normal = _plane(pts)
    posed = [im for im in rec.images.values()
             if im.has_pose and im.name in rel_of]
    centres = np.array([_pose(im)[1] for im in posed])
    if np.median((centres - origin) @ normal) < 0:    # normal towards cameras
        normal, ey = -normal, -ey
    plane = (origin, ex, ey, normal)

    plane_H, nadir, cam_h = {}, {}, {}
    for im, C in zip(posed, centres):
        rel = rel_of[im.name]
        camera = rec.cameras[im.camera_id]
        w = out[rel]['width'] or camera.width
        h = out[rel]['height'] or camera.height
        out[rel]['width'], out[rel]['height'] = w, h
        H = _pixels_to_plane(im, camera, plane, w, h)
        if H is None:
            continue
        plane_H[rel] = H
        nadir[rel] = np.array([(C - origin) @ ex, (C - origin) @ ey])
        cam_h[rel] = float((C - origin) @ normal)

    # plane -> east/north: one similarity over the camera ground positions
    S = np.eye(3)
    if to_enu is not None:
        src = [nadir[r] for r, _m in fixes if r in nadir]
        dst = [to_enu(m['lat'], m['lon']) for r, m in fixes if r in nadir]
        if len(src) >= 3:
            S_fit, res = _similarity_2d(src, dst)
            if S_fit is not None:
                S = S_fit
                say('reference plane to east/north: median %.1f m over %d '
                    'cameras' % (res, len(src)))
    for im in posed:
        rel = rel_of[im.name]
        if rel not in plane_H:
            continue
        T = S @ plane_H[rel]
        out[rel]['H'] = T / T[2, 2]
        n2 = S @ np.array([nadir[rel][0], nadir[rel][1], 1.0])
        height['camera_xy'][rel] = n2[:2]
        grid = _height_grid(im, rec, plane, cam_h[rel], out[rel]['width'],
                            out[rel]['height'], opts)
        if grid is not None:
            height['grids'][rel] = grid
    # the model is only used where both grid and camera are known
    height['camera_xy'] = {r: v for r, v in height['camera_xy'].items()
                           if r in height['grids']}
    span = [float(g.max() - g.min()) for g in height['grids'].values()]
    say('placed %d images; height grids for %d, median spread %.2f of the '
        'camera height [%.0f s]'
        % (sum(1 for v in out.values() if v['H'] is not None),
           len(height['grids']), np.median(span) if span else 0.0,
           time.time() - t0))
    if own_work and not opts.keep_work:
        shutil.rmtree(work_dir, ignore_errors=True)
    return out, height


def mix_placements(sfm, sfm_height, other, other_height):
    """Structure-from-motion placements where it has them, another
    registration's for the rest.

    Structure from motion holds the land frames of a site together, with
    their terrain, and leaves out the frames that are mostly water.  A
    registration that places every frame (hybrid with the joint refinement)
    disagrees with it by tens of metres as a whole, so the two cannot be
    joined by one transform.  The SfM frames keep their placement and height
    grid.  Every other frame is hung on the SfM frame nearest in time (the
    same trigger in another camera first) through the other registration's
    mapping between the two:  H_b = S_a R_a^-1 R_b.

    Only for a site SfM mostly holds.  Measured on the 2024 rig: at Two
    Headed (208 of 276 frames from SfM, the rest at most 4 triggers from one)
    detections landing on a detection in the next frame 71% -> 88% and on a
    repeat pass 20% -> 54% against hybrid with its height model.  Where SfM
    places a minority (17-32% at Castle Rock, South Rocks, Marmot) the
    frames hang 10-27 triggers away and repeat passes and counts break.

    Arguments and result are those of sfm_placements().  Returns the mixed
    (placements, height) and the number of frames attached.
    """
    placed = [r for r, v in sfm.items()
              if v.get('H') is not None and r in other
              and other[r].get('H') is not None]
    out = {r: dict(v) for r, v in other.items()}
    height = {'cell_px': sfm_height.get('cell_px'), 'grids': {},
              'camera_xy': {}}
    same_cell = other_height.get('cell_px') == sfm_height.get('cell_px')
    for r, v in sfm.items():
        if v.get('H') is not None:
            out[r] = dict(v)
            if r in sfm_height['grids'] and r in sfm_height['camera_xy']:
                height['grids'][r] = sfm_height['grids'][r]
                height['camera_xy'][r] = sfm_height['camera_xy'][r]
    if not placed:
        return out, height, 0
    step = np.array([sfm[r].get('timestep') or 0 for r in placed], float)
    cams = [sfm[r].get('cam') for r in placed]
    attached = 0
    for r, v in other.items():
        if sfm.get(r, {}).get('H') is not None or v.get('H') is None:
            continue
        t = v.get('timestep') or 0
        d = np.abs(step - t) + 0.5 * np.array(
            [c != v.get('cam') for c in cams]) * (step != t)
        a = placed[int(np.argmin(d))]
        try:
            T = np.asarray(sfm[a]['H']) @ np.linalg.inv(other[a]['H'])
        except np.linalg.LinAlgError:
            continue
        H = T @ np.asarray(v['H'])
        out[r]['H'] = H / H[2, 2]
        attached += 1
        g = (other_height.get('grids') or {}).get(r)
        c = (other_height.get('camera_xy') or {}).get(r)
        if same_cell and g is not None and c is not None:
            q = T @ np.array([c[0], c[1], 1.0])
            height['grids'][r] = g
            height['camera_xy'][r] = q[:2] / q[2]
    return out, height, attached
