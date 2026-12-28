"""Stereo calibration accepts a board with an odd number of corners.

The default 7 by 5 board has thirty-five. The optimizer checked that half the
track count was even, so it returned without calibrating.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference"))

import measurement_fixtures as rig  # noqa: E402


@pytest.mark.parametrize("columns,rows", [(8, 5), (7, 5)])
def test_board_calibrates(columns, rows, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from viame.measurement.ocv_optimize_stereo_cameras import (
        OptimizeStereoCameras)
    from viame.types import (CameraMap, FeatureD, FeatureTrackSet,
                             FeatureTrackState, LandmarkD,
                             SimpleCameraPerspective, SimpleLandmarkMap,
                             Track)

    world = np.array([[x * 30.0, y * 30.0, 0.0]
                      for y in range(rows) for x in range(columns)])
    rotation = rig._rodrigues(rig.CALIBRATION_ROTATION_VECTOR)
    translation = np.array(rig.CALIBRATION_TRANSLATION_MM)

    views = []
    for pose_rotation, pose_translation in rig.calibration_poses():
        left = world @ pose_rotation.T + pose_translation
        right = left @ rotation.T + translation
        views.append([
            (points @ np.array(k).T)[:, :2] / points[:, 2:]
            for points, k in ((left, rig.CALIBRATION_K_LEFT),
                              (right, rig.CALIBRATION_K_RIGHT))])

    tracks, landmarks = [], {}
    for camera in (0, 1):
        for corner in range(len(world)):
            index = camera * len(world) + corner
            track = Track(index)
            for frame, view in enumerate(views):
                track.append(FeatureTrackState(
                    frame, FeatureD(loc=list(view[camera][corner])), None))
            tracks.append(track)
            landmarks[index] = LandmarkD(list(world[corner]))

    calibrator = OptimizeStereoCameras()
    config = calibrator.get_configuration()
    config.set_value("image_width", str(rig.CALIBRATION_IMAGE_WIDTH))
    config.set_value("image_height", str(rig.CALIBRATION_IMAGE_HEIGHT))
    calibrator.set_configuration(config)
    cameras = CameraMap({0: SimpleCameraPerspective(),
                         1: SimpleCameraPerspective()})
    result = calibrator.optimize(cameras, FeatureTrackSet(tracks),
                                 SimpleLandmarkMap(landmarks))
    fitted = result.as_dict()
    focal = [fitted[c].intrinsics().focal_length() for c in (0, 1)]
    assert focal == pytest.approx([600.0, 610.0], rel=0.01)
