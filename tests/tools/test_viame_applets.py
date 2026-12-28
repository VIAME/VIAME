# This file is part of VIAME, and is distributed under an OSI-approved #
# BSD 3-Clause License. See either the root top-level LICENSE file or  #
# https://github.com/VIAME/VIAME/blob/main/LICENSE.txt for details.    #

"""Tests for the tools exposed as applets of the viame tool runner."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile

from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))

from viame_env import find_viame_install, get_sourced_env, get_viame_source


# Applets the runner must always know about
CORE_APPLETS = [
    "csv",
    "configs",
    "convert",
    "json",
    "resample",
    "score",
    "train",
    "runner",
]

# Longest a lazily dispatched applet may take to print its own help. Loading
# every plugin costs upwards of ten seconds, so this fails if the applet
# dispatch stops being lazy.
LAZY_DISPATCH_SECONDS = 8.0


@pytest.fixture(scope="module")
def viame_env():
    install = find_viame_install()
    if install is None:
        pytest.skip("No VIAME install found")
    return get_sourced_env(install)


@pytest.fixture(scope="module")
def scoring_data():
    folder = get_viame_source() / "examples" / "scoring_and_evaluation"
    computed = folder / "detections.csv"
    truth = folder / "groundtruth.csv"
    if not computed.exists() or not truth.exists():
        pytest.skip("Missing scoring example data")
    return computed, truth


@pytest.fixture(scope="module")
def a_pipeline():
    install = find_viame_install()
    if install is None:
        pytest.skip("No VIAME install found")
    path = install / "configs" / "pipelines" / "filter_enhance.pipe"
    if not path.exists():
        pytest.skip(f"Missing pipeline: {path}")
    return path


@pytest.fixture(scope="module")
def hough_pipeline():
    install = find_viame_install()
    if install is None:
        pytest.skip("No VIAME install found")
    path = install / "configs" / "pipelines" / "detector_simple_hough.pipe"
    if not path.exists():
        pytest.skip(f"Missing pipeline: {path}")
    return path


@pytest.fixture(scope="module")
def circles_image():
    path = (
        get_viame_source()
        / "tests"
        / "pipelines"
        / "pipelines_test_data"
        / "images"
        / "circles_3.jpg"
    )
    if not path.exists():
        pytest.skip(f"Missing test data: {path}")
    return path


@pytest.fixture(scope="module")
def detections_csv():
    path = (
        get_viame_source()
        / "examples"
        / "user_interfaces"
        / "example_detections.csv"
    )
    if not path.exists():
        pytest.skip(f"Missing test data: {path}")
    return path


def run_viame(env, *args, timeout=300, cwd=None):
    return subprocess.run(
        ["viame", *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class TestAppletDispatch:
    def test_help_lists_applets(self, viame_env):
        result = run_viame(viame_env, "help")
        assert result.returncode == 0

        for applet in CORE_APPLETS:
            assert f"  {applet} " in result.stdout, f"{applet} missing from help"

    def test_unknown_applet_is_reported(self, viame_env):
        result = run_viame(viame_env, "no-such-applet")
        assert result.returncode != 0
        assert "not found" in result.stderr

    def test_dispatch_does_not_load_every_plugin(self, viame_env):
        start = time.monotonic()
        result = run_viame(viame_env, "csv", "--help")
        elapsed = time.monotonic() - start

        assert result.returncode == 0
        assert elapsed < LAZY_DISPATCH_SECONDS, (
            f"csv --help took {elapsed:.1f}s; applet dispatch is loading "
            f"plugins it does not need"
        )


class TestCsvApplet:
    def test_print_types(self, viame_env, detections_csv, tmp_path):
        work = tmp_path / "types.csv"
        shutil.copy(detections_csv, work)

        result = run_viame(viame_env, "csv", "-i", str(work), "--print-types")

        assert result.returncode == 0
        assert "fish" in result.stdout
        assert "scallop" in result.stdout

    def test_input_may_be_positional(self, viame_env, detections_csv, tmp_path):
        work = tmp_path / "types.csv"
        shutil.copy(detections_csv, work)

        result = run_viame(viame_env, "csv", str(work), "--print-types")

        assert result.returncode == 0
        assert "fish" in result.stdout
        assert "scallop" in result.stdout

    def test_track_count(self, viame_env, detections_csv, tmp_path):
        work = tmp_path / "counts.csv"
        shutil.copy(detections_csv, work)

        result = run_viame(viame_env, "csv", "-i", str(work), "--track-count")

        assert result.returncode == 0
        assert "Track count: 992" in result.stdout

    def test_frame_id_shift_round_trips(self, viame_env, detections_csv, tmp_path):
        work = tmp_path / "shift.csv"
        shutil.copy(detections_csv, work)
        original = work.read_text()

        assert run_viame(viame_env, "csv", "-i", str(work), "--increase-fid").returncode == 0
        assert work.read_text() != original

        assert run_viame(viame_env, "csv", "-i", str(work), "--decrease-fid").returncode == 0
        assert work.read_text() == original

    def test_assign_uid_renumbers_from_one(self, viame_env, detections_csv, tmp_path):
        work = tmp_path / "uid.csv"
        shutil.copy(detections_csv, work)

        assert run_viame(viame_env, "csv", "-i", str(work), "--assign-uid").returncode == 0

        ids = [
            line.split(",")[0]
            for line in work.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        assert ids[:3] == ["1", "2", "3"]

    def test_malformed_number_names_file_and_line(self, viame_env, tmp_path):
        work = tmp_path / "bad.csv"
        work.write_text("# comment\n1,img.png,NAN_HERE,0,0,10,10,0.9,0,fish,0.9\n")

        result = run_viame(viame_env, "csv", "-i", str(work), "--increase-fid")

        assert result.returncode != 0
        assert "bad.csv:2" in result.stderr
        assert "NAN_HERE" in result.stderr

    def test_glob_matches_multiple_wildcards(self, viame_env, detections_csv, tmp_path):
        for name in ["det_a_tracks.csv", "det_b_tracks.csv", "unrelated.csv"]:
            shutil.copy(detections_csv, tmp_path / name)

        result = run_viame(
            viame_env, "csv", "-i", str(tmp_path / "det_*_tracks*.csv"), "--track-count"
        )

        assert result.returncode == 0
        assert result.stdout.count("Processing") == 2


def dive_doc():
    """A DIVE v2 document: 3 tracks, 5 states, one grouped track."""
    return {
        "version": 2,
        "fps": 5,
        "customTopLevel": {"kept": True},
        "tracks": {
            "1": {
                "id": 1,
                "begin": 0,
                "end": 3,
                "confidencePairs": [["fish", 0.9], ["scallop", 0.1]],
                "attributes": {"quality": "good"},
                "meta": {"source": "test"},
                "features": [
                    {
                        "frame": 0,
                        "bounds": [10, 10, 50, 50],
                        "keyframe": True,
                        "interpolate": True,
                        "notes": ["first"],
                        "geometry": {
                            "type": "FeatureCollection",
                            "features": [
                                {
                                    "type": "Feature",
                                    "properties": {"key": ""},
                                    "geometry": {
                                        "type": "Polygon",
                                        "coordinates": [
                                            [[10, 10], [50, 10], [50, 50], [10, 50], [10, 10]]
                                        ],
                                    },
                                }
                            ],
                        },
                    },
                    {
                        "frame": 2,
                        "bounds": [12, 12, 52, 52],
                        "keyframe": True,
                        "attributes": {"tag": "x"},
                    },
                    {
                        "frame": 3,
                        "bounds": [14, 14, 54, 54],
                        "keyframe": True,
                        "head": [20, 20],
                        "tail": [50, 50],
                        "fishLength": 42.4,
                    },
                ],
            },
            "2": {
                "id": 2,
                "begin": 0,
                "end": 0,
                "confidencePairs": [["fish", 0.7]],
                "attributes": {},
                "features": [{"frame": 0, "bounds": [100, 100, 120, 120], "keyframe": True}],
            },
            "3": {
                "id": 3,
                "begin": 1,
                "end": 1,
                "confidencePairs": [["weed", 0.2], ["scallop", 0.4]],
                "attributes": {},
                "features": [{"frame": 1, "bounds": [0, 0, 5, 5], "keyframe": True}],
            },
        },
        "groups": {
            "1": {
                "id": 1,
                "begin": 0,
                "end": 0,
                "confidencePairs": [["pair", 1.0]],
                "attributes": {},
                "members": {"2": {"ranges": [[0, 0]]}},
            },
        },
    }


def coco_doc():
    """A COCO document: 4 annotations over 3 tracks, two of them bare."""
    return {
        "info": {"description": "fixture", "year": 2026},
        "licenses": [],
        "custom": [1, 2, 3],
        "categories": [
            {"id": 1, "name": "fish"},
            {"id": 2, "name": "scallop", "supercategory": "shellfish"},
        ],
        "videos": [{"id": 1, "name": "clip", "annotation_fps": 5}],
        "tracks": [{"id": 7, "name": "7"}],
        "images": [
            {"id": 1, "file_name": "f0.png", "frame_index": 0, "video_id": 1},
            {"id": 2, "file_name": "f1.png", "frame_index": 1, "video_id": 1},
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 40, 40],
                "score": 0.9,
                "area": 1600,
                "iscrowd": 0,
                "track_id": 7,
                "confidence_pairs": [["fish", 0.9], ["scallop", 0.1]],
                "prob": [0.9, 0.1],
                "segmentation": [[10, 10, 50, 10, 50, 50, 10, 50]],
                "attributes": {"quality": "good"},
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [12, 12, 40, 40],
                "score": 0.8,
                "area": 1600,
                "iscrowd": 0,
                "track_id": 7,
                "keypoints": [{"xy": [20, 20], "keypoint_category": "head"}],
            },
            {
                "id": 3,
                "image_id": 1,
                "category_id": 2,
                "bbox": [100, 100, 20, 20],
                "score": 0.3,
                "area": 400,
                "iscrowd": 0,
            },
            {
                "id": 4,
                "image_id": 2,
                "category_id": 1,
                "bbox": [0, 0, 5, 5],
                "score": 0.6,
                "area": 25,
                "iscrowd": 0,
                "prob": [0.6, 0.0],
            },
        ],
    }


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2))
    return path


def read_json(path):
    return json.loads(path.read_text())


@pytest.fixture
def dive_json(tmp_path):
    return write_json(tmp_path / "tracks.json", dive_doc())


@pytest.fixture
def coco_json(tmp_path):
    return write_json(tmp_path / "annotations.json", coco_doc())


@pytest.fixture
def replace_file(tmp_path):
    def build(*rows):
        path = tmp_path / "synonyms.csv"
        path.write_text("".join(f"{old},{new}\n" for old, new in rows))
        return str(path)

    return build


class TestJsonAppletDive:
    def test_print_types_uses_the_top_scoring_pair(self, viame_env, dive_json):
        result = run_viame(viame_env, "json", "-i", str(dive_json), "--print-types")

        assert result.returncode == 0
        assert "fish" in result.stdout
        assert "scallop" in result.stdout
        # track 3 also scores weed, but lower than scallop
        assert "weed" not in result.stdout

    def test_input_may_be_positional(self, viame_env, dive_json):
        result = run_viame(viame_env, "json", str(dive_json), "--print-types")

        assert result.returncode == 0
        assert "fish" in result.stdout

    def test_track_count(self, viame_env, dive_json):
        result = run_viame(viame_env, "json", "-i", str(dive_json), "--track-count")

        assert result.returncode == 0
        assert "Track count: 3 , states = 5" in result.stdout

    def test_frame_shift_round_trips(self, viame_env, dive_json):
        assert run_viame(
            viame_env, "json", "-i", str(dive_json), "--increase-fid"
        ).returncode == 0

        shifted = read_json(dive_json)
        assert shifted["tracks"]["1"]["begin"] == 1
        assert shifted["tracks"]["1"]["features"][0]["frame"] == 1

        assert run_viame(
            viame_env, "json", "-i", str(dive_json), "--decrease-fid"
        ).returncode == 0
        assert read_json(dive_json) == dive_doc()

    def test_unknown_fields_survive_a_rewrite(self, viame_env, dive_json):
        assert run_viame(
            viame_env, "json", "-i", str(dive_json), "--increase-fid"
        ).returncode == 0

        written = read_json(dive_json)
        original = dive_doc()
        track = written["tracks"]["1"]

        assert track["features"][0]["geometry"] == \
            original["tracks"]["1"]["features"][0]["geometry"]
        assert track["features"][0]["notes"] == ["first"]
        assert track["attributes"] == {"quality": "good"}
        assert track["meta"] == {"source": "test"}
        assert written["customTopLevel"] == {"kept": True}
        assert written["groups"]["1"]["members"]["2"]["ranges"] == [[1, 1]]

    def test_frame_range_fixes_extents_and_drops_empty_tracks(self, viame_env, dive_json):
        result = run_viame(
            viame_env, "json", "-i", str(dive_json), "--lower-fid", "2", "--upper-fid", "3"
        )

        assert result.returncode == 0
        written = read_json(dive_json)

        assert sorted(written["tracks"]) == ["1"]
        track = written["tracks"]["1"]
        assert [f["frame"] for f in track["features"]] == [0, 1]
        assert track["begin"] == 0
        assert track["end"] == 1
        # the only group referenced track 2, which no longer exists
        assert written["groups"] == {}

    def test_filter_single_keeps_only_multi_state_tracks(self, viame_env, dive_json):
        result = run_viame(viame_env, "json", "-i", str(dive_json), "--filter-single")

        assert result.returncode == 0
        # tracks 2 and 3 each hold a single feature
        assert sorted(read_json(dive_json)["tracks"]) == ["1"]

    def test_assign_uid_renumbers_keys_ids_and_groups(self, viame_env, tmp_path):
        document = dive_doc()
        document["tracks"] = {}
        for old, new in (("1", 7), ("2", 2), ("3", 9)):
            track = dive_doc()["tracks"][old]
            track["id"] = new
            document["tracks"][str(new)] = track
        path = write_json(tmp_path / "renumber.json", document)

        assert run_viame(viame_env, "json", "-i", str(path), "--assign-uid").returncode == 0

        written = read_json(path)
        assert sorted(written["tracks"]) == ["1", "2", "3"]
        for key, track in written["tracks"].items():
            assert str(track["id"]) == key
        assert list(written["groups"]["1"]["members"]) == ["2"]

    def test_replace_file_collapses_confidence_pairs(
        self, viame_env, dive_json, replace_file
    ):
        result = run_viame(
            viame_env, "json", "-i", str(dive_json),
            "--replace-file", replace_file(("fish", "Fish")),
        )

        assert result.returncode == 0
        tracks = read_json(dive_json)["tracks"]
        assert tracks["1"]["confidencePairs"] == [["Fish", 1.0]]
        assert tracks["2"]["confidencePairs"] == [["Fish", 1.0]]
        assert tracks["3"]["confidencePairs"] == [["scallop", 1.0]]

    def test_version_one_is_upgraded(self, viame_env, tmp_path):
        legacy = {}
        for key, track in dive_doc()["tracks"].items():
            track["trackId"] = track.pop("id")
            legacy[key] = track
        path = write_json(tmp_path / "v1.json", legacy)

        assert run_viame(viame_env, "json", "-i", str(path), "--increase-fid").returncode == 0

        written = read_json(path)
        assert written["version"] == 2
        assert sorted(written) == ["groups", "tracks", "version"]
        assert all("trackId" not in track for track in written["tracks"].values())
        assert sorted(track["id"] for track in written["tracks"].values()) == [1, 2, 3]

    def test_conf_threshold_reports_without_writing(self, viame_env, dive_json):
        result = run_viame(
            viame_env, "json", "-i", str(dive_json),
            "--conf-threshold", "0.5", "--print-filtered",
        )

        assert result.returncode == 0
        # track 3 scores 0.4 on its best pair
        assert "Id: 3 filtered" in result.stdout
        assert read_json(dive_json) == dive_doc()

    def test_validate_reports_a_bad_extent(self, viame_env, dive_json):
        document = dive_doc()
        document["tracks"]["1"]["end"] = 99
        write_json(dive_json, document)

        result = run_viame(viame_env, "json", "-i", str(dive_json), "--validate")

        assert result.returncode != 0
        assert "track 1" in result.stdout

    def test_print_fps(self, viame_env, dive_json, tmp_path):
        result = run_viame(viame_env, "json", "-i", str(dive_json), "--print-fps")
        assert result.returncode == 0
        assert result.stdout.strip().endswith(",5")

        document = dive_doc()
        del document["fps"]
        silent = write_json(tmp_path / "nofps.json", document)

        result = run_viame(viame_env, "json", "-i", str(silent), "--print-fps")
        assert result.returncode == 0
        assert result.stdout.strip().endswith(",unlisted")


class TestJsonAppletCoco:
    def test_print_types_by_category_name(self, viame_env, coco_json):
        result = run_viame(
            viame_env, "json", "-i", str(coco_json), "--print-types", "--track-count"
        )

        assert result.returncode == 0
        assert "fish 2" in result.stdout
        assert "scallop 1" in result.stdout

    def test_track_count_mixes_track_id_and_bare_annotations(self, viame_env, coco_json):
        result = run_viame(viame_env, "json", "-i", str(coco_json), "--track-count")

        assert result.returncode == 0
        assert "Track count: 3 , states = 4" in result.stdout

    def test_frame_shift_touches_only_frame_index(self, viame_env, coco_json):
        assert run_viame(
            viame_env, "json", "-i", str(coco_json), "--increase-fid"
        ).returncode == 0

        written = read_json(coco_json)
        original = coco_doc()

        assert [image["frame_index"] for image in written["images"]] == [1, 2]
        for key in ("annotations", "info", "licenses", "custom", "categories", "tracks"):
            assert written[key] == original[key]

    def test_assign_uid_gives_bare_annotations_fresh_ids(self, viame_env, coco_json):
        assert run_viame(
            viame_env, "json", "-i", str(coco_json), "--assign-uid"
        ).returncode == 0

        written = read_json(coco_json)
        assert [a["track_id"] for a in written["annotations"]] == [1, 1, 2, 3]
        assert sorted(track["id"] for track in written["tracks"]) == [1, 2, 3]

    def test_replace_file_merges_categories(self, viame_env, coco_json, replace_file):
        result = run_viame(
            viame_env, "json", "-i", str(coco_json),
            "--replace-file", replace_file(("scallop", "fish")),
        )

        assert result.returncode == 0
        written = read_json(coco_json)

        assert written["categories"] == [{"id": 1, "name": "fish"}]
        assert [a["category_id"] for a in written["annotations"]] == [1, 1, 1, 1]
        assert written["annotations"][0]["confidence_pairs"] == [["fish", 1.0]]
        assert written["annotations"][0]["prob"] == [1.0]
        assert written["annotations"][3]["prob"] == [1.0]

    def test_conf_threshold_then_filter_single(self, viame_env, coco_json):
        result = run_viame(
            viame_env, "json", "-i", str(coco_json),
            "--conf-threshold", "0.5", "--filter-single",
        )

        assert result.returncode == 0
        # annotation 3 scores 0.3; 4 is then the only state of its track
        assert [a["id"] for a in read_json(coco_json)["annotations"]] == [1, 2]

    def test_frame_range_drops_images(self, viame_env, coco_json):
        result = run_viame(
            viame_env, "json", "-i", str(coco_json), "--lower-fid", "1", "--upper-fid", "1"
        )

        assert result.returncode == 0
        written = read_json(coco_json)

        assert [(i["id"], i["frame_index"]) for i in written["images"]] == [(2, 0)]
        assert [a["id"] for a in written["annotations"]] == [2, 4]

    def test_missing_frame_index_is_an_error(self, viame_env, coco_json):
        document = coco_doc()
        del document["images"][0]["frame_index"]
        write_json(coco_json, document)

        result = run_viame(viame_env, "json", "-i", str(coco_json), "--increase-fid")

        assert result.returncode != 0
        assert "frame_index" in result.stderr
        assert str(coco_json.name) in result.stderr
        assert read_json(coco_json) == document

    def test_validate_reports_a_dangling_image(self, viame_env, coco_json):
        document = coco_doc()
        document["annotations"][2]["image_id"] = 99
        write_json(coco_json, document)

        result = run_viame(viame_env, "json", "-i", str(coco_json), "--validate")

        assert result.returncode != 0
        assert "annotation" in result.stdout

    def test_print_fps_from_the_video_entry(self, viame_env, coco_json):
        result = run_viame(viame_env, "json", "-i", str(coco_json), "--print-fps")

        assert result.returncode == 0
        assert result.stdout.strip().endswith(",5")


class TestJsonAppletCommon:
    def test_malformed_json_names_the_file(self, viame_env, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text('{"tracks": [')

        result = run_viame(viame_env, "json", "-i", str(path), "--track-count")

        assert result.returncode != 0
        assert "bad.json" in result.stderr

    def test_unknown_structure_is_rejected(self, viame_env, tmp_path):
        path = tmp_path / "odd.json"
        path.write_text('{"hello": 1}')

        result = run_viame(viame_env, "json", "-i", str(path), "--track-count")

        assert result.returncode != 0
        assert "format" in result.stderr

    def test_format_override_is_honoured(self, viame_env, coco_json):
        result = run_viame(
            viame_env, "json", "-i", str(coco_json), "--format", "dive", "--track-count"
        )

        assert result.returncode != 0
        assert "tracks" in result.stderr

    def test_directory_recursion_and_glob(self, viame_env, tmp_path):
        root = tmp_path / "a"
        (root / "b").mkdir(parents=True)
        write_json(root / "x.json", dive_doc())
        write_json(root / "b" / "y.json", dive_doc())
        write_json(root / "z.coco.json", coco_doc())

        recursive = run_viame(viame_env, "json", "-i", str(root), "--track-count")
        assert recursive.returncode == 0
        assert recursive.stdout.count("Processing") == 3
        assert "Track count: 9 , states = 14" in recursive.stdout

        globbed = run_viame(
            viame_env, "json", "-i", str(root / "*.coco.json"), "--track-count"
        )
        assert globbed.returncode == 0
        assert globbed.stdout.count("Processing") == 1

    def test_comp_file_lists_per_file_type_counts(self, viame_env, tmp_path):
        root = tmp_path / "many"
        root.mkdir()
        write_json(root / "one.json", dive_doc())
        write_json(root / "two.json", dive_doc())
        report = tmp_path / "out.csv"

        result = run_viame(
            viame_env, "json", "-i", str(root),
            "--comp-file", str(report), "--print-types", "--track-count",
        )

        assert result.returncode == 0
        rows = [line for line in report.read_text().splitlines() if line]
        assert rows[0] == "file_name, fish, scallop"
        assert len(rows) == 3
        assert all(row.endswith(", 2, 1") for row in rows[1:])

    def test_help_is_lazy(self, viame_env):
        start = time.monotonic()
        result = run_viame(viame_env, "json", "--help")
        elapsed = time.monotonic() - start

        assert result.returncode == 0
        assert elapsed < LAZY_DISPATCH_SECONDS


class TestResampleTracksApplet:
    def test_doubling_the_rate_adds_states(self, viame_env, detections_csv, tmp_path):
        output = tmp_path / "resampled.csv"

        result = run_viame(
            viame_env,
            "resample",
            "-i", str(detections_csv),
            "-o", str(output),
            "--input-rate", "5",
            "--output-rate", "10",
        )

        assert result.returncode == 0
        assert output.exists()

        states = [
            line
            for line in output.read_text().splitlines()
            if line and not line.startswith("#")
        ]
        assert len(states) > 0

    def test_missing_rates_are_rejected(self, viame_env, detections_csv, tmp_path):
        result = run_viame(
            viame_env,
            "resample",
            "-i", str(detections_csv),
            "-o", str(tmp_path / "out.csv"),
        )

        assert result.returncode != 0


GEOMETRY_TRUTH = """\
1,f0.png,0,10,10,110,110,1.0,100,fish,1.0,(kp) head 60 10,(kp) tail 60 110,(poly) 60 10 110 60 60 110 10 60
2,f0.png,0,200,200,300,300,1.0,100,fish,1.0,(kp) head 200 250,(kp) tail 300 250,(poly) 200 200 300 200 300 300 200 300
"""

# Track 1 is a near-perfect match. Track 2 shares its box exactly but the
# computed outline covers only half of it, so polygon matching at IoU 0.6
# must reject the pair that box matching accepts.
GEOMETRY_COMPUTED = """\
1,f0.png,0,12,10,112,110,0.9,96,fish,0.9,(kp) head 62 12,(kp) tail 60 108,(poly) 62 10 112 60 62 110 12 60
2,f0.png,0,200,200,300,300,0.8,-1,fish,0.8,(kp) head 205 250,(kp) tail 295 250,(poly) 200 200 300 200 200 300
"""


@pytest.fixture
def geometry_data(tmp_path):
    truth = tmp_path / "truth.csv"
    computed = tmp_path / "computed.csv"
    truth.write_text(GEOMETRY_TRUTH)
    computed.write_text(GEOMETRY_COMPUTED)
    return computed, truth


# MaxN sequences. a: computed track 1 skips frame 1, crab is missed, weed is
# phantom. b: fish over-counted, so pooling the two sequences would differ.
MAXN_TRUTH = {
    "a": """\
1,a0.png,0,10,10,30,30,1,-1,fish,1
1,a1.png,1,10,10,30,30,1,-1,fish,1
1,a2.png,2,10,10,30,30,1,-1,fish,1
2,a1.png,1,100,10,120,30,1,-1,fish,1
3,a0.png,0,200,10,220,30,1,-1,crab,1
""",
    "b": """\
1,b0.png,0,10,10,30,30,1,-1,fish,1
""",
}

MAXN_COMPUTED = {
    "a": """\
1,a0.png,0,10,10,30,30,0.9,-1,fish,0.9
1,a2.png,2,10,10,30,30,0.9,-1,fish,0.9
2,a1.png,1,100,10,120,30,0.8,-1,fish,0.8
4,a2.png,2,300,10,320,30,0.7,-1,weed,0.7
""",
    "b": """\
1,b0.png,0,10,10,30,30,0.9,-1,fish,0.9
2,b0.png,0,100,10,120,30,0.9,-1,fish,0.9
3,b0.png,0,200,10,220,30,0.9,-1,fish,0.9
""",
}


@pytest.fixture
def maxn_data(tmp_path):
    for name, content in (("computed", MAXN_COMPUTED), ("truth", MAXN_TRUTH)):
        (tmp_path / name).mkdir()
        for sequence, text in content.items():
            (tmp_path / name / f"{sequence}.csv").write_text(text)
    return tmp_path / "computed", tmp_path / "truth"


class TestScoreMaxN:
    def test_maxn_in_json_and_report(self, viame_env, maxn_data, tmp_path):
        computed, truth = maxn_data
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env, "score", str(computed), str(truth),
            "--per-class", "-o", str(metrics),
        )

        assert result.returncode == 0, result.stderr
        scores = json.loads(metrics.read_text())

        # a: fish 2 vs 2, crab 1 vs 0, weed 0 vs 1; b: fish 1 vs 3
        assert scores["maxn_truth"] == 4
        assert scores["maxn_computed"] == 6
        assert scores["maxn_error"] == 4
        assert scores["maxn_missed"] == 1
        assert scores["maxn_phantom"] == 1
        # a peaks at 2 on both sides, b is 1 against 3
        assert scores["maxn_all_error"] == 2

        fish = scores["per_class"]["fish"]
        assert fish["maxn_truth"] == 3
        assert fish["maxn_computed"] == 5
        assert fish["maxn_error"] == 2
        assert scores["per_class"]["crab"]["maxn_error"] == 1
        assert scores["per_class"]["weed"]["maxn_computed"] == 1

        # Only a's fish passes; the other three pairs each cap at 1
        assert scores["maxn_pairs"] == 4
        assert scores["maxn_passed"] == 1
        assert scores["maxn_pass_rate"] == pytest.approx(0.25)
        assert scores["maxn_rel_error"] == pytest.approx(0.75)
        assert fish["maxn_pairs"] == 2
        assert fish["maxn_passed"] == 1
        assert fish["maxn_pass_rate"] == pytest.approx(0.5)
        assert fish["maxn_rel_error"] == pytest.approx(0.5)
        assert scores["per_class"]["weed"]["maxn_rel_error"] == 1
        assert scores["per_class"]["weed"]["maxn_pass_rate"] == 0
        assert scores["config"]["maxn_count_tolerance"] == pytest.approx(0.2)
        assert scores["config"]["maxn_fill_gaps"] is True

        assert "--- MaxN ---" in result.stdout
        assert "MaxN Error:             4" in result.stdout
        assert "MaxN Rel Error:         0.7500" in result.stdout
        assert "MaxN Pass Rate:         1/4 (25.0%)" in result.stdout
        assert "MaxN Err" in result.stdout
        assert "MaxN Pass" in result.stdout

        # Truth pairs are a's fish and crab and b's fish; crab has no proposal
        assert scores["maxn_truth_pairs"] == 3
        assert scores["maxn_frame_hits"] == 2
        assert scores["maxn_frame_hit_rate"] == pytest.approx(2 / 3)
        assert scores["maxn_frame_recall"] == pytest.approx(2 / 3)
        assert scores["maxn_frame_distance"] == pytest.approx(10 / 3)
        assert scores["maxn_all_frame_hit_rate"] == 1
        assert scores["maxn_all_frame_recall"] == 1
        assert scores["maxn_all_frame_distance"] == 0
        assert scores["config"]["maxn_distance_cap"] == 10
        assert (fish["maxn_frame_hits"], fish["maxn_truth_pairs"]) == (2, 2)
        assert fish["maxn_frame_hit_rate"] == 1
        assert fish["maxn_frame_recall"] == 1
        assert fish["maxn_frame_distance"] == 0
        crab = scores["per_class"]["crab"]
        assert (crab["maxn_frame_hits"], crab["maxn_truth_pairs"]) == (0, 1)
        assert crab["maxn_frame_recall"] == 0
        assert crab["maxn_frame_distance"] == 10
        assert scores["per_class"]["weed"]["maxn_truth_pairs"] == 0

        assert "MaxN frame:" in result.stdout
        assert "Hit Rate:             2/3 (66.7%)" in result.stdout
        assert "Recall:               0.6667" in result.stdout
        assert "Mean Distance:        3.3333 s" in result.stdout
        assert "Hit Rate (all):       100.0%" in result.stdout
        assert "Frame Hit" in result.stdout
        assert "Frame Dist" in result.stdout

    def test_maxn_no_fill_gaps(self, viame_env, maxn_data, tmp_path):
        computed, truth = maxn_data
        scores = self.score(viame_env, computed, truth, tmp_path,
                            "--maxn-no-fill-gaps")

        # a's track 1 no longer counts on frame 1, so its fish are 2 vs 1
        assert scores["maxn_error"] == 5
        assert scores["maxn_passed"] == 0
        assert scores["config"]["maxn_fill_gaps"] is False

    @staticmethod
    def score(viame_env, computed, truth, tmp_path, *options):
        metrics = tmp_path / "metrics.json"
        result = run_viame(
            viame_env, "score", str(computed), str(truth),
            "-o", str(metrics), *options,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(metrics.read_text())

    @staticmethod
    def school(count, frame, fps=None):
        """count one-frame fish tracks on a frame, as VIAME CSV text."""
        head = f"# metadata, fps: {fps}\n" if fps else ""
        return head + "".join(
            f"{i},f{frame}.png,{frame},{50 * i},10,{50 * i + 20},30,0.9,-1,"
            "fish,0.9\n" for i in range(1, count + 1))

    def test_maxn_pass_needs_the_right_time(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"
        truth.write_text(self.school(2, 10))

        computed.write_text(self.school(2, 10))
        on_time = self.score(viame_env, computed, truth, tmp_path)
        assert (on_time["maxn_passed"], on_time["maxn_pairs"]) == (1, 1)
        assert on_time["maxn_pass_rate"] == 1

        # Same count 8 frames late: 1.6 s at the fallback 5 fps
        computed.write_text(self.school(2, 18))
        late = self.score(viame_env, computed, truth, tmp_path)
        assert late["maxn_error"] == 0
        assert late["maxn_rel_error"] == 0
        assert (late["maxn_passed"], late["maxn_pairs"]) == (0, 1)

        wide = self.score(viame_env, computed, truth, tmp_path,
                          "--maxn-time-margin", "2")
        assert wide["maxn_passed"] == 1
        assert wide["config"]["maxn_time_margin"] == 2

        fast = self.score(viame_env, computed, truth, tmp_path,
                          "--maxn-frame-rate", "10")
        assert fast["maxn_passed"] == 1

        # A much higher peak elsewhere fails, with the error capped at 1
        computed.write_text(self.school(2, 10) + self.school(9, 40))
        high = self.score(viame_env, computed, truth, tmp_path)
        assert high["maxn_error"] == 7
        assert high["maxn_rel_error"] == 1
        assert high["maxn_passed"] == 0

    def test_maxn_frame_rate_from_metadata(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"
        computed.write_text(self.school(2, 18))

        # 8 frames is 0.8 s at the file's 10 fps, whatever the fallback says
        truth.write_text(self.school(2, 10, fps=10))
        assert self.score(viame_env, computed, truth, tmp_path)["maxn_passed"] == 1
        assert self.score(viame_env, computed, truth, tmp_path,
                          "--maxn-frame-rate", "1")["maxn_passed"] == 1
        assert self.score(viame_env, computed, truth, tmp_path,
                          "--maxn-time-margin", "0.5")["maxn_passed"] == 0

        # The groundtruth file's rate wins over the computed file's
        truth.write_text(self.school(2, 10, fps=2))
        computed.write_text(self.school(2, 18, fps=10))
        assert self.score(viame_env, computed, truth, tmp_path)["maxn_passed"] == 0

        truth.write_text(self.school(2, 10))
        assert self.score(viame_env, computed, truth, tmp_path)["maxn_passed"] == 1

    def test_maxn_tolerance(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"

        # Off by one passes at a truth of 5 (floor(0.2 * 5) = 1), not at 4
        for count, expected in ((5, 1), (4, 0)):
            truth.write_text(self.school(count, 3))
            for off in (-1, 1):
                computed.write_text(self.school(count + off, 3))
                scores = self.score(viame_env, computed, truth, tmp_path)
                assert scores["maxn_passed"] == expected, (count, off)
                assert scores["maxn_rel_error"] == pytest.approx(1 / count)

        truth.write_text(self.school(5, 3))
        computed.write_text(self.school(4, 3))
        strict = self.score(viame_env, computed, truth, tmp_path,
                            "--maxn-tolerance", "0.1")
        assert strict["maxn_passed"] == 0

        # A phantom class fails however loose the tolerance
        computed.write_text(self.school(5, 3) + "9,f3.png,3,900,10,920,30,0.9,-1,weed,0.9\n")
        phantom = self.score(viame_env, computed, truth, tmp_path,
                             "--maxn-tolerance", "0.5")
        assert (phantom["maxn_passed"], phantom["maxn_pairs"]) == (1, 2)
        assert phantom["maxn_rel_error"] == pytest.approx(0.5)

    @staticmethod
    def tracks(count, first, last, label="fish", first_id=1):
        """count tracks of a label with a state on every frame first..last."""
        return "".join(
            f"{i},f{frame}.png,{frame},{50 * i},10,{50 * i + 20},30,0.9,-1,"
            f"{label},0.9\n" for i in range(first_id, first_id + count)
            for frame in range(first, last + 1))

    def test_maxn_frame_hit_needs_the_right_place(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"
        truth.write_text(self.school(2, 10))

        # 4 frames late is 0.8 s at the fallback 5 fps, with the wrong count
        computed.write_text(self.school(5, 14))
        near = self.score(viame_env, computed, truth, tmp_path)
        assert near["maxn_passed"] == 0
        assert (near["maxn_frame_hits"], near["maxn_truth_pairs"]) == (1, 1)
        # The frame is right, the count is over by more than the truth
        assert near["maxn_weighted_error"] == pytest.approx(1 / 3, abs=1e-3)
        assert near["maxn_frame_hit_rate"] == 1
        assert near["maxn_frame_recall"] == 1
        assert near["maxn_frame_distance"] == pytest.approx(0.8)

        computed.write_text(self.school(2, 18))
        far = self.score(viame_env, computed, truth, tmp_path)
        assert (far["maxn_frame_hits"], far["maxn_truth_pairs"]) == (0, 1)
        assert far["maxn_frame_recall"] == 0
        assert far["maxn_frame_distance"] == pytest.approx(1.6)
        assert far["maxn_all_frame_hit_rate"] == 0

        wide = self.score(viame_env, computed, truth, tmp_path,
                          "--maxn-time-margin", "2")
        assert wide["maxn_frame_hits"] == 1
        assert wide["maxn_frame_recall"] == 1

        # 8 frames is 0.8 s at the groundtruth file's 10 fps
        truth.write_text(self.school(2, 10, fps=10))
        fast = self.score(viame_env, computed, truth, tmp_path)
        assert fast["maxn_frame_hits"] == 1
        assert fast["maxn_frame_distance"] == pytest.approx(0.8)

    def test_maxn_frame_plateaus_and_ties(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"

        # Truth sits at its MaxN for 101 frames: anywhere along it hits
        truth.write_text(self.tracks(4, 0, 100))
        for frame in (0, 60, 100):
            computed.write_text(self.school(4, frame))
            scores = self.score(viame_env, computed, truth, tmp_path)
            assert scores["maxn_frame_hits"] == 1, frame
            assert scores["maxn_frame_distance"] == 0, frame

        # Computed runs of 3, 21 and 3 frames tie: the proposal is frame 30
        truth.write_text(self.school(2, 30))
        computed.write_text(self.tracks(2, 0, 2) + self.tracks(2, 20, 40, first_id=3)
                            + self.tracks(2, 60, 62, first_id=5))
        longest = self.score(viame_env, computed, truth, tmp_path)
        assert longest["maxn_frame_hits"] == 1
        assert longest["maxn_frame_distance"] == 0

        # Equal runs: the first one wins, centred 29 frames from the truth
        computed.write_text(self.tracks(2, 0, 2) + self.tracks(2, 29, 31, first_id=3))
        earliest = self.score(viame_env, computed, truth, tmp_path)
        assert earliest["maxn_frame_hits"] == 0
        assert earliest["maxn_frame_distance"] == pytest.approx(5.8)

    def test_maxn_frame_recall_and_distance_cap(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"

        # Three fish throughout, a fourth on frames 20..22; proposal at frame 5
        truth.write_text(self.tracks(3, 0, 30) + self.tracks(1, 20, 22, first_id=4))
        computed.write_text(self.school(4, 5))
        partial = self.score(viame_env, computed, truth, tmp_path)
        assert partial["maxn_error"] == 0
        assert partial["maxn_frame_hits"] == 0
        assert partial["maxn_frame_recall"] == pytest.approx(0.75)
        assert partial["maxn_all_frame_recall"] == pytest.approx(0.75)
        assert partial["maxn_frame_distance"] == pytest.approx(3.0)

        # 100 frames is 20 s, capped at 10 s by default
        truth.write_text(self.school(1, 0))
        computed.write_text(self.school(1, 100))
        assert self.score(viame_env, computed, truth,
                          tmp_path)["maxn_frame_distance"] == 10
        capped = self.score(viame_env, computed, truth, tmp_path,
                            "--maxn-distance-cap", "4")
        assert capped["maxn_frame_distance"] == 4
        assert capped["maxn_all_frame_distance"] == 4
        assert capped["config"]["maxn_distance_cap"] == 4

    def test_maxn_frame_wrong_labels(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"
        truth.write_text(self.tracks(3, 10, 12))

        # Right place under the wrong label: the class misses, all-class hits
        computed.write_text(self.tracks(3, 10, 12, label="crab"))
        scores = self.score(viame_env, computed, truth, tmp_path, "--per-class")
        assert (scores["maxn_frame_hits"], scores["maxn_truth_pairs"]) == (0, 1)
        assert scores["maxn_frame_hit_rate"] == 0
        assert scores["maxn_frame_recall"] == 0
        assert scores["maxn_frame_distance"] == 10
        assert scores["maxn_all_frame_hit_rate"] == 1
        assert scores["maxn_all_frame_recall"] == 1
        assert scores["maxn_all_frame_distance"] == 0
        assert scores["per_class"]["fish"]["maxn_frame_distance"] == 10
        assert scores["per_class"]["crab"]["maxn_truth_pairs"] == 0

    def test_maxn_class_lists(self, viame_env, tmp_path):
        truth = tmp_path / "truth.csv"
        computed = tmp_path / "computed.csv"
        truth.write_text(self.tracks(3, 10, 12) + self.tracks(2, 10, 12, label="unknown", first_id=4))
        computed.write_text(self.tracks(3, 10, 12))

        scores = self.score(viame_env, computed, truth, tmp_path)
        assert (scores["maxn_frame_hits"], scores["maxn_truth_pairs"]) == (1, 2)

        # An ignored class is no longer something to find
        scores = self.score(viame_env, computed, truth, tmp_path,
                            "--maxn-ignore-classes", "unknown")
        assert (scores["maxn_frame_hits"], scores["maxn_truth_pairs"]) == (1, 1)
        assert scores["maxn_error"] == 0

        scores = self.score(viame_env, computed, truth, tmp_path,
                            "--maxn-classes", "unknown")
        assert (scores["maxn_frame_hits"], scores["maxn_truth_pairs"]) == (0, 1)

    def test_maxn_absent_without_tracking(self, viame_env, maxn_data, tmp_path):
        computed, truth = maxn_data
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env, "score", str(computed), str(truth),
            "--per-class", "--no-tracking", "-o", str(metrics),
        )

        assert result.returncode == 0, result.stderr
        scores = json.loads(metrics.read_text())
        assert scores["maxn_truth"] == 0
        assert "maxn_error" not in scores["per_class"]["fish"]


class TestScoreApplet:
    def test_positional_files(self, viame_env, scoring_data, tmp_path):
        computed, truth = scoring_data
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env, "score", str(computed), str(truth), "-o", str(metrics)
        )

        assert result.returncode == 0, result.stderr
        assert "precision" in json.loads(metrics.read_text())

    def test_positional_folders(self, viame_env, scoring_data, tmp_path):
        computed, truth = scoring_data
        for name, source in (("computed", computed), ("truth", truth)):
            (tmp_path / name).mkdir()
            shutil.copy(source, tmp_path / name / "sequence.csv")
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env,
            "score",
            str(tmp_path / "computed"),
            str(tmp_path / "truth"),
            "-o", str(metrics),
        )

        assert result.returncode == 0, result.stderr
        assert "precision" in json.loads(metrics.read_text())

    def test_flag_and_positional_may_mix(self, viame_env, scoring_data, tmp_path):
        computed, truth = scoring_data
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env, "score", "-c", str(computed), str(truth), "-o", str(metrics)
        )

        assert result.returncode == 0, result.stderr
        assert metrics.exists()

    def test_missing_truth_is_reported(self, viame_env, scoring_data):
        computed, _ = scoring_data

        result = run_viame(viame_env, "score", str(computed))

        assert result.returncode != 0
        assert "No ground truth" in result.stderr

    def test_writes_metrics_json(self, viame_env, scoring_data, tmp_path):
        computed, truth = scoring_data
        metrics = tmp_path / "metrics.json"

        result = run_viame(
            viame_env,
            "score",
            "-c", str(computed),
            "-t", str(truth),
            "-o", str(metrics),
        )

        assert result.returncode == 0
        assert metrics.exists()
        loaded = json.loads(metrics.read_text())
        assert "precision" in loaded
        assert loaded["config"]["match_mode"] == "box"
        assert "sweep" not in loaded

    def test_sweep_records_every_threshold(self, viame_env, scoring_data, tmp_path):
        computed, truth = scoring_data
        metrics = tmp_path / "metrics.json"
        sweep_dir = tmp_path / "sweep"

        result = run_viame(
            viame_env,
            "score",
            "-c", str(computed),
            "-t", str(truth),
            "-o", str(metrics),
            "--per-class",
            "--sweep-thresholds",
            "--sweep-interval", "5",
            "--output-sweep", str(sweep_dir),
            "--no-print",
        )

        assert result.returncode == 0
        loaded = json.loads(metrics.read_text())
        curves = loaded["sweep"]["curves"]
        assert "overall" in curves
        assert set(loaded["per_class"]) <= set(curves)
        overall = curves["overall"]
        assert overall["thresholds"] == [0.0, 0.2, 0.4, 0.6, 0.8]
        assert len(overall["mota"]) == 5
        assert set(overall["best"]) == {"idf1", "idf1_thresh", "mota", "mota_thresh"}
        assert (sweep_dir / "sweep_curves.csv").exists()
        # the aggregate curve must not leak into the DIVE filter
        assert "overall" not in (sweep_dir / "class_metrics.csv").read_text()

    def test_sweep_leaves_the_headline_matching_in_place(
        self, viame_env, scoring_data, tmp_path
    ):
        computed, truth = scoring_data
        plain = tmp_path / "plain.json"
        swept = tmp_path / "swept.json"

        run_viame(viame_env, "score", "-c", str(computed), "-t", str(truth),
                  "-o", str(plain), "--no-print")
        run_viame(viame_env, "score", "-c", str(computed), "-t", str(truth),
                  "-o", str(swept), "--sweep-thresholds", "--sweep-interval", "4",
                  "--output-sweep", str(tmp_path / "sweep"), "--no-print")

        a = json.loads(plain.read_text())["confusion_matrix"]
        b = json.loads(swept.read_text())["confusion_matrix"]
        assert a == b

    def test_matches_export_accounts_for_every_object(
        self, viame_env, scoring_data, tmp_path
    ):
        computed, truth = scoring_data
        metrics = tmp_path / "metrics.json"
        matches = tmp_path / "matches.json"

        result = run_viame(
            viame_env,
            "score",
            "-c", str(computed),
            "-t", str(truth),
            "-o", str(metrics),
            "--output-matches", str(matches),
            "--no-print",
        )

        assert result.returncode == 0
        loaded = json.loads(metrics.read_text())
        rows = json.loads(matches.read_text())["rows"]
        counts = {}
        for row in rows:
            counts[row[2]] = counts.get(row[2], 0) + 1
        assert counts["tp"] == loaded["true_positives"]
        assert counts["fp"] == loaded["false_positives"]
        assert counts["fn"] == loaded["false_negatives"]

    def test_polygon_matching_rejects_a_poor_outline(
        self, viame_env, geometry_data, tmp_path
    ):
        computed, truth = geometry_data

        def score(mode):
            out = tmp_path / f"{mode}.json"
            result = run_viame(
                viame_env, "score", "-c", str(computed), "-t", str(truth),
                "--iou", "0.6", "--match-mode", mode, "-o", str(out), "--no-print",
            )
            assert result.returncode == 0
            return json.loads(out.read_text())

        box = score("box")
        polygon = score("polygon")

        assert box["true_positives"] == 2
        assert polygon["true_positives"] == 1
        assert polygon["false_positives"] == 1
        assert polygon["false_negatives"] == 1
        assert box["polygon_pairs"] == 2
        assert box["mean_polygon_iou"] < box["mean_iou"]

    def test_keypoint_and_length_metrics(self, viame_env, geometry_data, tmp_path):
        computed, truth = geometry_data
        out = tmp_path / "metrics.json"

        result = run_viame(
            viame_env, "score", "-c", str(computed), "-t", str(truth),
            "-o", str(out), "--no-print",
        )

        assert result.returncode == 0
        loaded = json.loads(out.read_text())
        assert loaded["keypoint_pairs"] == 2
        assert loaded["keypoint_pck"] == 1.0
        assert loaded["head_mean_error"] == pytest.approx((8 ** 0.5 + 5) / 2, abs=1e-4)
        assert loaded["length_pairs"] == 2
        # 96 vs 100 from the length column, 90 vs 100 from the keypoints
        assert loaded["length_mae"] == pytest.approx(7.0, abs=1e-4)
        assert loaded["length_bias"] == pytest.approx(-7.0, abs=1e-4)

    def test_rejects_an_unknown_match_mode(self, viame_env, geometry_data, tmp_path):
        computed, truth = geometry_data
        result = run_viame(
            viame_env, "score", "-c", str(computed), "-t", str(truth),
            "--match-mode", "mask",
        )
        assert result.returncode != 0


class TestTrainArguments:
    """`train [input] [config]` takes the data folder and .conf positionally.

    Nothing here trains: an empty data folder stops the run right after the
    arguments have been resolved.
    """

    @staticmethod
    def _train(env, *args):
        return run_viame(env, "train", *args, "--no-query", timeout=600)

    @pytest.fixture
    def default_conf(self):
        install = find_viame_install()
        if install is None:
            pytest.skip("No VIAME install found")
        path = install / "configs" / "pipelines" / "train_detector_default.conf"
        if not path.exists():
            pytest.skip("Missing default training config")
        return path

    @pytest.fixture
    def data(self, tmp_path):
        folder = tmp_path / "data"
        folder.mkdir()
        return folder

    def test_folder_then_config(self, viame_env, data, default_conf):
        result = self._train(viame_env, str(data), str(default_conf))

        assert "No config given" not in result.stdout
        assert "no sub-folders" in result.stdout + result.stderr

    def test_config_then_folder(self, viame_env, data, default_conf):
        result = self._train(viame_env, str(default_conf), str(data))

        assert "No config given" not in result.stdout
        assert "no sub-folders" in result.stdout + result.stderr

    def test_folder_alone_uses_the_default_config(self, viame_env, data):
        result = self._train(viame_env, str(data))

        assert "No config given, using" in result.stdout
        assert "train_detector_default.conf" in result.stdout
        assert "no sub-folders" in result.stdout + result.stderr

    def test_conf_shorthand_takes_a_folder(self, viame_env, data, default_conf):
        result = run_viame(
            viame_env, str(default_conf), str(data), "--no-query", timeout=600
        )

        assert "No config given" not in result.stdout
        assert "no sub-folders" in result.stdout + result.stderr

    def test_unknown_positional_is_reported(self, viame_env, tmp_path):
        result = self._train(viame_env, str(tmp_path / "nope"))

        assert result.returncode != 0
        assert "Unrecognized argument" in result.stderr

    def test_folder_given_twice_is_reported(self, viame_env, data):
        result = self._train(viame_env, str(data), "-i", str(data))

        assert result.returncode != 0
        assert "given twice" in result.stderr

    def test_help_describes_the_positionals(self, viame_env):
        result = run_viame(viame_env, "train", "--help")

        assert "viame train [input] [config]" in result.stdout


class TestRunDispatch:
    """`run` covers batch processing and executing a single pipeline file."""

    @staticmethod
    def _mode(result):
        if "usage: run.py" in result.stdout:
            return "batch"
        if "pipe-file" in result.stdout:
            return "pipeline"
        return "unknown"

    def test_bare_pipe_file_selects_the_pipeline_runner(self, viame_env, a_pipeline):
        result = run_viame(viame_env, "run", str(a_pipeline), "--help")
        assert self._mode(result) == "pipeline"

    def test_pipe_file_after_a_setting_is_still_positional(self, viame_env, a_pipeline):
        result = run_viame(viame_env, "run", "-s", "k=v", str(a_pipeline), "--help")
        assert self._mode(result) == "pipeline"

    def test_flags_only_selects_the_batch_driver(self, viame_env, tmp_path):
        result = run_viame(viame_env, "run", "-d", str(tmp_path), "--help")
        assert self._mode(result) == "batch"

    def test_pipeline_given_as_a_flag_value_selects_the_batch_driver(
        self, viame_env, a_pipeline
    ):
        result = run_viame(viame_env, "run", "-p", str(a_pipeline), "--help")
        assert self._mode(result) == "batch"

    def test_setting_holding_a_pipe_path_selects_the_batch_driver(
        self, viame_env, a_pipeline
    ):
        result = run_viame(viame_env, "run", "-s", f"x={a_pipeline}", "--help")
        assert self._mode(result) == "batch"

    def test_help_describes_both_modes(self, viame_env):
        result = run_viame(viame_env, "run", "--help")

        assert result.returncode == 0
        assert "two modes" in result.stdout
        assert "viame help runner" in result.stdout

    def test_pipeline_mode_matches_the_runner_applet(self, viame_env, a_pipeline):
        through_run = run_viame(viame_env, "run", str(a_pipeline), "--help")
        through_runner = run_viame(viame_env, "runner", str(a_pipeline), "--help")

        assert through_run.stdout == through_runner.stdout

    def test_pipe_file_with_an_input_selects_the_batch_driver(
        self, viame_env, a_pipeline, tmp_path
    ):
        result = run_viame(viame_env, "run", str(a_pipeline), str(tmp_path), "--help")
        assert self._mode(result) == "batch"

    def test_bare_pipe_shorthand_selects_the_pipeline_runner(self, viame_env, a_pipeline):
        result = run_viame(viame_env, str(a_pipeline), "--help")
        assert self._mode(result) == "pipeline"

    def test_staged_pipeline_runs_each_stage(
        self, viame_env, hough_pipeline, circles_image, tmp_path
    ):
        body = hough_pipeline.read_text().replace(
            "include common_default_input_with_downsampler.pipe",
            f"include {hough_pipeline.parent}/common_default_input_with_downsampler.pipe",
        )
        staged = tmp_path / "staged.pipe"
        staged.write_text(f"pipeline stage 1:\n{body}\npipeline stage 2:\n{body}\n")
        (tmp_path / "list.txt").write_text(f"{circles_image}\n")

        result = run_viame(
            viame_env, "run", str(staged),
            "-s", "input:video_filename=list.txt",
            "-s", "detector_writer:file_name=out.csv",
            cwd=tmp_path,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert "=== Pipeline stage 2 of 2 ===" in result.stdout
        assert "All 2 pipeline stage(s) completed successfully" in result.stdout
        assert (tmp_path / "out.csv").exists()
        assert not list(tmp_path.glob(".viame_stage_*"))

    def test_runner_runs_a_staged_pipeline(
        self, viame_env, hough_pipeline, circles_image, tmp_path
    ):
        # DIVE and the batch driver call "viame runner -p <file>"
        body = hough_pipeline.read_text().replace(
            "include common_default_input_with_downsampler.pipe",
            f"include {hough_pipeline.parent}/common_default_input_with_downsampler.pipe",
        )
        staged = tmp_path / "staged.pipe"
        staged.write_text(f"pipeline stage 1:\n{body}\npipeline stage 2:\n{body}\n")
        (tmp_path / "list.txt").write_text(f"{circles_image}\n")

        result = run_viame(
            viame_env, "runner", "-p", str(staged),
            "-s", "input:video_filename=list.txt",
            "-s", "detector_writer:file_name=out.csv",
            cwd=tmp_path,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert "All 2 pipeline stage(s) completed successfully" in result.stdout
        assert (tmp_path / "out.csv").exists()

    def test_help_describes_the_shorthand(self, viame_env):
        result = run_viame(viame_env, "run", "--help")
        assert "viame run <pipeline> <video|image|image-list.txt|folder>" in result.stdout


class TestRunShorthand:
    """`run <pipeline> <input>` processes one video, image or image list."""

    @staticmethod
    def _run(env, cwd, *args):
        return run_viame(env, "run", *args, "-o", "out", "--no-reset-prompt", cwd=cwd)

    @staticmethod
    def _detection_rows(cwd, stem):
        path = cwd / "out" / f"{stem}_detections.csv"
        assert path.exists(), sorted(p.name for p in (cwd / "out").iterdir())
        return [
            line for line in path.read_text().splitlines()
            if line and not line.startswith("#")
        ]

    def test_image(self, viame_env, hough_pipeline, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, str(hough_pipeline), "circles.jpg")

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "circles")) >= 1

    def test_image_list(self, viame_env, hough_pipeline, circles_image, tmp_path):
        (tmp_path / "list.txt").write_text(f"{circles_image}\n")
        result = self._run(viame_env, tmp_path, str(hough_pipeline), "list.txt")

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "list")) >= 1

    def test_video(self, viame_env, hough_pipeline, circles_image, tmp_path):
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available to build a clip")
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-y", "-loop", "1",
                "-i", str(circles_image), "-t", "1", "-r", "5",
                "-pix_fmt", "yuv420p", str(tmp_path / "clip.mp4"),
            ],
            check=True,
        )
        result = self._run(viame_env, tmp_path, str(hough_pipeline), "clip.mp4")

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "clip")) >= 1

    def test_folder(self, viame_env, hough_pipeline, circles_image, tmp_path):
        folder = tmp_path / "images"
        folder.mkdir()
        for name in ("one.jpg", "two.jpg"):
            shutil.copy(circles_image, folder / name)
        result = self._run(viame_env, tmp_path, str(hough_pipeline), "images")

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "images")) >= 2

    def test_bare_pipeline_name(self, viame_env, hough_pipeline, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, hough_pipeline.stem, "circles.jpg")

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "circles")) >= 1

    def test_input_may_precede_the_pipeline(
        self, viame_env, hough_pipeline, circles_image, tmp_path
    ):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, "circles.jpg", str(hough_pipeline))

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "circles")) >= 1

    def test_pipeline_flag_takes_a_positional_input(
        self, viame_env, hough_pipeline, circles_image, tmp_path
    ):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(
            viame_env, tmp_path, "-p", str(hough_pipeline), "circles.jpg"
        )

        assert "ERROR" not in result.stdout, result.stdout
        assert len(self._detection_rows(tmp_path, "circles")) >= 1

    def test_missing_pipe_file_is_reported(self, viame_env, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, "no_such.pipe", "circles.jpg")

        assert "Unable to find no_such.pipe" in result.stdout

    def test_too_many_positionals_is_reported(self, viame_env, hough_pipeline, tmp_path):
        result = self._run(viame_env, tmp_path, str(hough_pipeline), "a.jpg", "b.jpg")

        assert "At most one input" in result.stdout

    def test_two_pipelines_is_reported(self, viame_env, hough_pipeline, a_pipeline, tmp_path):
        result = self._run(viame_env, tmp_path, str(hough_pipeline), str(a_pipeline))

        assert "both name a pipeline" in result.stdout

    def test_no_pipeline_is_reported(self, viame_env, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, "circles.jpg", "nothing")

        assert "neither names a pipeline" in result.stdout


@pytest.fixture(scope="module")
def rf_detr_weights():
    install = find_viame_install()
    if install is None:
        pytest.skip("No VIAME install found")
    path = install / "configs" / "pipelines" / "models" / "generic_rf_detr_704.pth"
    if not path.exists():
        pytest.skip(f"Missing model: {path}")
    return path


class TestRunModelFile:
    """`run <model file> [input]` wraps bare weights in the default detector."""

    @staticmethod
    def _run(env, cwd, *args):
        return run_viame(env, "run", *args, "-o", "out", "--no-reset-prompt", cwd=cwd)

    def test_help_describes_model_files(self, viame_env):
        result = run_viame(viame_env, "run", "--help")
        assert "model.pt|.pth|.ckpt|.weights|.onnx|.zip" in result.stdout

    def test_bare_onnx_runs_on_an_image(self, viame_env, circles_image, tmp_path):
        install = find_viame_install()
        package = install / "configs" / "pipelines" / "models" / "fish_deim_v2_1024.zip"
        if not package.exists():
            pytest.skip(f"Missing model: {package}")
        with zipfile.ZipFile(package) as zf:
            for member in zf.namelist():
                if member.endswith((".onnx", ".modelspec.json")):
                    (tmp_path / Path(member).name).write_bytes(zf.read(member))
        onnx = next(tmp_path.glob("*.onnx"))
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, onnx.name, "circles.jpg")

        assert "ERROR" not in result.stdout, result.stdout
        assert "ONNX detector package, runs with the onnx detector" in result.stdout
        assert (tmp_path / "out" / "circles_detections.csv").exists()

    def test_lone_model_file_only_reports_its_kind(self, viame_env, rf_detr_weights, tmp_path):
        result = self._run(viame_env, tmp_path, str(rf_detr_weights))

        assert result.returncode == 0, result.stdout + result.stderr
        assert "RF-DETR checkpoint, runs with the rf_detr detector" in result.stdout
        assert not (tmp_path / "out").exists()

    def test_unrecognized_checkpoint_is_reported(self, viame_env, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        (tmp_path / "weights.pt").write_bytes(b"not a checkpoint")
        result = self._run(viame_env, tmp_path, "weights.pt", "circles.jpg")

        assert "not runnable" in result.stdout
        assert not (tmp_path / "out").exists()

    def test_zip_with_several_pipelines_needs_a_choice(
        self, viame_env, circles_image, tmp_path
    ):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        with zipfile.ZipFile(tmp_path / "pipes.zip", "w") as zf:
            zf.writestr("detector.pipe", "")
            zf.writestr("tracker.pipe", "")
        result = self._run(viame_env, tmp_path, "pipes.zip", "circles.jpg")

        assert "holds several pipelines" in result.stdout
        assert "1) detector.pipe" in result.stdout
        assert "2) tracker.pipe" in result.stdout

    def test_zipped_pipeline_runs_on_a_folder(
        self, viame_env, hough_pipeline, circles_image, tmp_path
    ):
        flat = tmp_path / "detector.pipe"
        flattened = run_viame(
            viame_env, "pipeline", "flatten", str(hough_pipeline), "-o", str(flat)
        )
        assert flattened.returncode == 0, flattened.stderr
        with zipfile.ZipFile(tmp_path / "detector.zip", "w") as zf:
            zf.write(flat, "detector.pipe")
        folder = tmp_path / "images"
        folder.mkdir()
        for name in ("one.jpg", "two.jpg"):
            shutil.copy(circles_image, folder / name)

        result = self._run(viame_env, tmp_path, "detector.zip", "images")

        assert "ERROR" not in result.stdout, result.stdout
        assert (tmp_path / "out" / "images_detections.csv").exists()

    def test_rf_detr_checkpoint_runs_on_an_image(
        self, viame_env, rf_detr_weights, circles_image, tmp_path
    ):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, str(rf_detr_weights), "circles.jpg")

        assert "ERROR" not in result.stdout, result.stdout
        assert "RF-DETR checkpoint" in result.stdout
        path = tmp_path / "out" / "circles_detections.csv"
        assert path.exists(), result.stdout + result.stderr

    def test_input_may_precede_the_model(
        self, viame_env, rf_detr_weights, circles_image, tmp_path
    ):
        shutil.copy(circles_image, tmp_path / "circles.jpg")
        result = self._run(viame_env, tmp_path, "circles.jpg", str(rf_detr_weights))

        assert "ERROR" not in result.stdout, result.stdout
        assert (tmp_path / "out" / "circles_detections.csv").exists()


class TestInspectApplet:
    """`viame inspect <path>` names the file type, checks it, and says whether
    VIAME can run it."""

    @staticmethod
    def _inspect(env, *args):
        result = run_viame(env, "inspect", *args, "--json")
        assert result.stdout.strip(), result.stderr
        return json.loads(result.stdout), result

    def test_image(self, viame_env, circles_image):
        [report], result = self._inspect(viame_env, str(circles_image))
        assert result.returncode == 0
        assert report["category"] == "image"
        assert report["format"] == "standard JPEG"
        assert report["integrity"].startswith("ok")
        assert report["runnable"] and report["command"].startswith("viame run <pipeline>")

    def test_truncated_image_is_corrupt(self, viame_env, circles_image, tmp_path):
        data = circles_image.read_bytes()
        (tmp_path / "cut.jpg").write_bytes(data[: len(data) // 2])
        [report], result = self._inspect(viame_env, str(tmp_path / "cut.jpg"))
        assert result.returncode == 1
        assert report["integrity"].startswith("corrupt")
        assert not report["runnable"]

    def test_mislabeled_extension_is_flagged(self, viame_env, circles_image, tmp_path):
        shutil.copy(circles_image, tmp_path / "circles.png")
        [report], _ = self._inspect(viame_env, str(tmp_path / "circles.png"))
        assert report["category"] == "image"
        assert "non-standard" in report["format"] and "JPEG" in report["format"]

    def test_not_an_image_at_all(self, viame_env, tmp_path):
        (tmp_path / "fake.jpg").write_bytes(b"hello there, not an image at all")
        [report], _ = self._inspect(viame_env, str(tmp_path / "fake.jpg"))
        assert report["integrity"].startswith("corrupt")

    def test_video(self, viame_env, circles_image, tmp_path):
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not available to build a clip")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-y", "-loop", "1", "-i", str(circles_image),
             "-t", "1", "-r", "5", "-pix_fmt", "yuv420p", str(tmp_path / "clip.mp4")],
            check=True,
        )
        [report], _ = self._inspect(viame_env, str(tmp_path / "clip.mp4"))
        assert report["category"] == "video"
        assert "h264" in report["detail"]
        assert report["integrity"].startswith("ok")
        assert report["runnable"]

    def test_garbage_video_is_corrupt(self, viame_env, tmp_path):
        (tmp_path / "clip.mp4").write_bytes(b"\x00" * 4096)
        [report], _ = self._inspect(viame_env, str(tmp_path / "clip.mp4"))
        assert report["category"] == "video"
        assert report["integrity"].startswith("corrupt")

    def test_image_list_and_missing_entries(self, viame_env, circles_image, tmp_path):
        (tmp_path / "list.txt").write_text(f"{circles_image}\n")
        [report], _ = self._inspect(viame_env, str(tmp_path / "list.txt"))
        assert report["category"] == "image list"
        assert report["runnable"]

        (tmp_path / "list.txt").write_text(f"{circles_image}\n/no/such/image.jpg\n")
        [report], _ = self._inspect(viame_env, str(tmp_path / "list.txt"))
        assert "missing" in report["integrity"]
        assert not report["runnable"]

    def test_folder(self, viame_env, circles_image, tmp_path):
        folder = tmp_path / "images"
        folder.mkdir()
        shutil.copy(circles_image, folder / "one.jpg")
        [report], _ = self._inspect(viame_env, str(folder))
        assert report["category"] == "folder"
        assert report["detail"].startswith("1 images")
        assert report["runnable"]

    def test_complete_pipeline(self, viame_env, hough_pipeline):
        [report], _ = self._inspect(viame_env, str(hough_pipeline))
        assert report["category"] == "pipeline"
        assert report["viame"] == "complete pipeline"
        assert report["integrity"].startswith("ok")
        assert report["command"].startswith(f"viame run {hough_pipeline}")

    def test_embedded_pipeline_is_not_runnable_alone(self, viame_env, tmp_path):
        (tmp_path / "detector.pipe").write_text(
            "process detector_input\n  :: image_filter\n"
            "  :filter:type vxl_convert_image\n\n"
            "process detector_output\n  :: merge_detection_sets\n\n"
            "connect from detector_input.image\n        to   detector_output.image\n"
        )
        [report], _ = self._inspect(viame_env, str(tmp_path / "detector.pipe"))
        assert report["category"] == "pipeline"
        assert "embedded" in report["viame"]
        assert not report["runnable"]

    def test_pipeline_with_a_bad_include(self, viame_env, tmp_path):
        (tmp_path / "broken.pipe").write_text("include no_such_file.pipe\n")
        [report], _ = self._inspect(viame_env, str(tmp_path / "broken.pipe"))
        assert report["integrity"].startswith("corrupt")

    def test_training_config(self, viame_env):
        install = find_viame_install()
        conf = install / "configs" / "pipelines" / "train_detector_default.conf"
        if not conf.exists():
            pytest.skip("Missing default training config")
        [report], _ = self._inspect(viame_env, str(conf))
        assert report["category"] == "training configuration"
        assert report["command"].startswith("viame train -c")

    def test_viame_csv(self, viame_env, detections_csv):
        [report], _ = self._inspect(viame_env, str(detections_csv))
        assert report["category"] == "VIAME CSV annotations"
        assert "rows" in report["detail"] and "classes" in report["detail"]
        assert report["integrity"].startswith("ok")
        assert not report["runnable"]

    def test_broken_csv_row(self, viame_env, detections_csv, tmp_path):
        text = detections_csv.read_text() + "1,img.png,notanumber,1,2,3,4,0.5,0\n"
        (tmp_path / "bad.csv").write_text(text)
        [report], _ = self._inspect(viame_env, str(tmp_path / "bad.csv"))
        assert report["integrity"].startswith("corrupt")

    def test_dive_and_coco_json(self, viame_env, dive_json, coco_json):
        [dive, coco], _ = self._inspect(viame_env, str(dive_json), str(coco_json))
        assert dive["category"] == "DIVE annotations"
        assert dive["detail"].startswith("2 tracks") or "tracks" in dive["detail"]
        assert coco["category"] == "COCO annotations"
        assert "annotations" in coco["detail"]

    def test_invalid_json(self, viame_env, tmp_path):
        (tmp_path / "bad.json").write_text("{not json")
        [report], _ = self._inspect(viame_env, str(tmp_path / "bad.json"))
        assert report["integrity"].startswith("corrupt")

    def test_model_file(self, viame_env, rf_detr_weights):
        [report], _ = self._inspect(viame_env, str(rf_detr_weights))
        assert report["category"] == "model"
        assert report["detail"] == "RF-DETR checkpoint"
        assert "rf_detr detector" in report["viame"]
        assert report["runnable"]

    def test_corrupt_checkpoint(self, viame_env, tmp_path):
        (tmp_path / "weights.pt").write_bytes(b"junk junk junk")
        [report], _ = self._inspect(viame_env, str(tmp_path / "weights.pt"))
        assert report["integrity"].startswith("corrupt")

    def test_add_on_pack_and_packaged_pipeline(self, viame_env, tmp_path):
        with zipfile.ZipFile(tmp_path / "pack.zip", "w") as zf:
            zf.writestr("configs/pipelines/detector_x.pipe", "")
            zf.writestr("configs/pipelines/models/x.pth", "")
        with zipfile.ZipFile(tmp_path / "trained.zip", "w") as zf:
            zf.writestr("detector.pipe", "")
            zf.writestr("trained_detector.pth", "")
        [pack, trained], _ = self._inspect(
            viame_env, str(tmp_path / "pack.zip"), str(tmp_path / "trained.zip"))
        assert pack["category"] == "add-on model pack"
        assert pack["command"].startswith("viame add-ons install")
        assert trained["category"] == "packaged pipeline"
        assert trained["command"].startswith("viame run")

    def test_missing_and_unknown_files(self, viame_env, tmp_path):
        (tmp_path / "notes.md").write_text("hello\n")
        [missing, unknown], result = self._inspect(
            viame_env, str(tmp_path / "nope.jpg"), str(tmp_path / "notes.md"))
        assert result.returncode == 1
        assert missing["integrity"] == "missing"
        assert unknown["category"] == "unknown" and unknown["format"] == "text"

    def test_text_output_lists_every_field(self, viame_env, circles_image):
        result = run_viame(viame_env, "inspect", str(circles_image))
        for key in ("type:", "format:", "integrity:", "viame:", "runnable:"):
            assert key in result.stdout


class TestPythonScriptApplets:
    def test_shim_runs_the_script(self, viame_env):
        result = run_viame(viame_env, "run", "--help")

        assert result.returncode == 0
        assert "usage: run.py" in result.stdout

    def test_help_subcommand_matches_script_help(self, viame_env):
        direct = run_viame(viame_env, "run", "--help")
        forwarded = run_viame(viame_env, "help", "run")

        assert forwarded.returncode == 0
        assert forwarded.stdout == direct.stdout

    def test_script_exit_code_is_propagated(self, viame_env):
        result = run_viame(viame_env, "run", "--not-a-real-flag")

        assert result.returncode != 0


class TestAddOnApplet:
    @staticmethod
    def _fake_addon(tmp_path):
        install = tmp_path / "install"
        (install / "bin").mkdir(parents=True)
        (install / "configs").mkdir()

        archive = tmp_path / "fake.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("configs/pipelines/detector_fake.pipe", "process x :: y\n")
            zf.writestr("configs/pipelines/models/fake.zip", "weights")
        md5 = hashlib.md5(archive.read_bytes()).hexdigest()

        listing = tmp_path / "addons.csv"
        listing.write_text(
            f"FAKE, file:///nowhere/fake.zip, A fake add-on, {md5}, "
            f'ALL-PLATFORMS, "PYTORCH", models/fake.zip\n'
        )
        return install, archive, listing

    def _run(self, env, install, listing, *args):
        return run_viame(
            env, "add-ons", "--install-dir", str(install), "--csv", str(listing), *args
        )

    def test_list_reads_the_install_csv(self, viame_env):
        result = run_viame(viame_env, "add-ons", "list")

        assert result.returncode == 0, result.stderr
        assert "GENERIC" in result.stdout
        assert "DEFAULT-FISH" in result.stdout

    def test_install_from_file_and_status(self, viame_env, tmp_path):
        install, archive, listing = self._fake_addon(tmp_path)

        before = self._run(viame_env, install, listing, "list")
        assert "FAKE" in before.stdout and "not installed" in before.stdout

        result = self._run(
            viame_env, install, listing, "install", "FAKE", "--from-file", str(archive)
        )
        assert result.returncode == 0, result.stderr
        assert (install / "configs/pipelines/detector_fake.pipe").exists()
        assert (install / "configs/pipelines/models/fake.zip").exists()

        after = self._run(viame_env, install, listing, "list", "--json")
        entry = next(e for e in json.loads(after.stdout) if e["name"] == "FAKE")
        assert entry["status"] == "installed"

        again = self._run(
            viame_env, install, listing, "install", "FAKE", "--from-file", str(archive)
        )
        assert "already installed" in again.stdout

        (install / "configs/pipelines/models/fake.zip").unlink()
        removed = self._run(viame_env, install, listing, "list", "--json")
        entry = next(e for e in json.loads(removed.stdout) if e["name"] == "FAKE")
        assert entry["status"] == "not installed"

    def test_checksum_mismatch_needs_explicit_override(self, viame_env, tmp_path):
        install, archive, listing = self._fake_addon(tmp_path)
        listing.write_text(listing.read_text().replace(
            hashlib.md5(archive.read_bytes()).hexdigest(), "0" * 32))

        refused = self._run(
            viame_env, install, listing, "install", "FAKE", "--from-file", str(archive)
        )
        assert refused.returncode != 0
        assert "checksum mismatch" in refused.stderr
        assert not (install / "configs/pipelines/models/fake.zip").exists()

        forced = self._run(
            viame_env, install, listing, "install", "FAKE", "--from-file",
            str(archive), "--ignore-checksum",
        )
        assert forced.returncode == 0, forced.stderr

        listed = self._run(viame_env, install, listing, "list", "--json")
        entry = next(e for e in json.loads(listed.stdout) if e["name"] == "FAKE")
        assert entry["status"] == "installed"

    def test_unknown_add_on_is_reported(self, viame_env, tmp_path):
        install, _, listing = self._fake_addon(tmp_path)
        result = self._run(viame_env, install, listing, "install", "NOPE")

        assert result.returncode != 0
        assert 'unknown add-on "NOPE"' in result.stderr


SMALL_PIPE = """\
config _scheduler
  type = pythread_per_process

include common_default_input.pipe

process detector
  :: image_object_detector
  :detector:type                               netharn
  block detector:netharn
    relativepath deployed =                    models/missing.zip
  endblock

process writer :: detected_object_output
  file_name = detections.csv  # output
  writer:type = viame_csv

connect from input.image
        to   detector.image
connect from detector.detected_object_set
        to   writer.detected_object_set
"""


@pytest.fixture
def small_pipe(tmp_path):
    install = find_viame_install()
    if install is None:
        pytest.skip("No VIAME install found")
    path = tmp_path / "small.pipe"
    path.write_text(SMALL_PIPE)
    return path


class TestPipelineApplet:
    def test_info_lists_processes_from_includes(self, viame_env, small_pipe):
        result = run_viame(viame_env, "pipeline", "info", "--json", str(small_pipe))

        assert result.returncode == 0
        info = json.loads(result.stdout)
        names = {p["name"] for p in info["processes"]}
        assert {"input", "detector", "writer"} <= names
        assert info["settings"]["detector:detector:type"]["value"] == "netharn"
        assert any(c["from"] == "input.image" for c in info["connections"])

    def test_get_reports_values_and_missing_keys(self, viame_env, small_pipe):
        result = run_viame(
            viame_env, "pipeline", "get", str(small_pipe),
            "writer:file_name", "writer:nope",
        )

        assert result.returncode != 0
        assert "writer:file_name = detections.csv" in result.stdout
        assert "writer:nope" in result.stderr

    def test_set_edits_both_syntaxes_in_place(self, viame_env, small_pipe):
        result = run_viame(
            viame_env, "pipeline", "set", str(small_pipe),
            "-s", "detector:detector:type=darknet",
            "-s", "writer:file_name=out.csv",
            "-s", "input:video_reader:type=vidl_ffmpeg",
        )

        assert result.returncode == 0, result.stderr
        text = small_pipe.read_text()
        assert ":detector:type                               darknet" in text
        assert "file_name = out.csv  # output" in text
        assert "config input\n  video_reader:type = vidl_ffmpeg" in text

    def test_check_finds_bad_connections_and_paths(self, viame_env, small_pipe):
        small_pipe.write_text(
            SMALL_PIPE + "connect from ghost.port\n        to writer.image\n"
        )
        result = run_viame(viame_env, "pipeline", "check", str(small_pipe))

        assert result.returncode != 0
        assert 'unknown process "ghost"' in result.stdout
        assert "missing file" in result.stdout

        relaxed = run_viame(
            viame_env, "pipeline", "check", "--ignore-missing-files",
            str(small_pipe),
        )
        assert 'unknown process "ghost"' in relaxed.stdout
        assert "warning:" in relaxed.stdout

    def test_check_asks_the_registry_about_names(self, viame_env, tmp_path):
        # Both parse; neither can run. A removed process type, and an
        # implementation no build registers.
        removed = tmp_path / "removed_process.pipe"
        removed.write_text("process in\n  :: collate\n")
        missing = tmp_path / "missing_impl.pipe"
        missing.write_text(
            "process detector\n  :: image_object_detector\n"
            "  :detector:type                               no_such_detector\n"
        )

        result = run_viame(viame_env, "pipeline", "check", str(removed))
        assert result.returncode != 0, result.stdout
        assert "no such process of type 'collate'" in result.stdout

        result = run_viame(viame_env, "pipeline", "check", str(missing))
        assert result.returncode != 0, result.stdout
        assert 'detector:type selects "no_such_detector"' in result.stdout

        syntax_only = run_viame(
            viame_env, "pipeline", "check", "--no-resolve", str(removed), str(missing)
        )
        assert syntax_only.returncode == 0, syntax_only.stdout

    def test_flatten_inlines_includes(self, viame_env, small_pipe, tmp_path):
        out = tmp_path / "flat.pipe"
        result = run_viame(
            viame_env, "pipeline", "flatten", str(small_pipe), "-o", str(out)
        )

        assert result.returncode == 0, result.stderr
        text = out.read_text()
        assert not any(
            line.startswith("include ") for line in text.splitlines()
        )
        assert "process input" in text
        assert "relativepath deployed =" in text

        # --no-resolve: this is about what flattening writes, and netharn,
        # which the small pipeline selects, is not in every build.
        flat_check = run_viame(
            viame_env, "pipeline", "check", "--ignore-missing-files",
            "--no-resolve", str(out)
        )
        assert flat_check.returncode == 0, flat_check.stdout

    def test_multicam_generates_a_connected_pipeline(self, viame_env, tmp_path):
        result = run_viame(
            viame_env, "pipeline", "multicam", "--cams", "3",
            "--mode", "suppressor", "--detector", "sea_lion_fusion_two_class",
            "--output-dir", str(tmp_path),
        )

        assert result.returncode == 0, result.stderr
        out = tmp_path / "suppressor_sea_lion_fusion_two_class_3-cam.pipe"
        assert out.exists()
        text = out.read_text()
        assert "n_input = 3" in text
        assert "include common_sea_lion_fusion_two_class_cam3.pipe" in text
        assert "to suppressor.image3" in text
        assert "homog_writer3" in text
