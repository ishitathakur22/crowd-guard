import json
from hashlib import md5
from io import BytesIO
from zipfile import ZipFile

import pytest

from backend.datasets import load_trajectory_scenes
from scripts.fit_sfm import fit_and_evaluate
from scripts import prepare_hermes
from scripts.prepare_hermes import FPS, prepare_fit, prepare_replay, read_tracks


@pytest.fixture
def venue_path(tmp_path):
    path = tmp_path / "venue.json"
    path.write_text(json.dumps({
        "width": 8, "height": 5, "origin_m": [-2, -1],
        "walls": [[2, 0]],
        "gates": [{"id": "north", "position": [1, 1], "line": [[1, 0], [1, 3]], "inward": [1, 0]}],
        "exits": [[7, 2]],
    }), encoding="utf-8")
    return path


def test_replay_preserves_native_timing_and_does_not_fill_annotation_gaps(tmp_path, venue_path):
    source = tmp_path / "trial.txt"
    source.write_text(
        "#framerate: 16\n#unit: cm\n8 106 -75 25 160\n"
        "7 104 -100 50 170\n7 1040 -100 50 170\n9 107 -800 25 155\n",
        encoding="utf-8",
    )
    output = tmp_path / "replay"
    annotations = prepare_replay(source, venue_path, 104, 107, output)
    rows = [json.loads(line) for line in annotations.read_text(encoding="utf-8").splitlines()]
    assert rows == [
        {"timestamp_sec": 0, "people": [{"track_id": 7, "x": 1, "y": 1.5}]},
        {"timestamp_sec": 2 / FPS, "people": [{"track_id": 8, "x": 1.25, "y": 1.25}]},
        {"timestamp_sec": 3 / FPS, "people": []},
    ]
    reference = json.loads((output / "reference.json").read_text(encoding="utf-8"))
    assert reference["missing_source_frames"] == 1 and reference["trajectory_samples_in_venue"] == 2
    with pytest.raises(FileExistsError):
        prepare_replay(source, venue_path, 104, 107, output)


def test_whole_trial_split_loads_and_runs_in_motion_fitter(tmp_path):
    train, test = (tmp_path / name for name in ("lab-a.txt", "lab-b.txt"))
    for source, offset in ((train, 0), (test, 25)):
        source.write_text(
            "".join(f"7 {frame} {offset + 8 * frame} 120 170\n" for frame in range(12)),
            encoding="utf-8",
        )
    manifest = prepare_fit([train], [test], tmp_path / "fit")
    scenes = load_trajectory_scenes(manifest)
    assert [(row.scene_id, row.split, row.fps) for row in scenes] == [
        ("lab-a", "train", FPS), ("lab-b", "test", FPS),
    ]
    assert scenes[1].frames[2][7] == pytest.approx((0.41, 1.2))
    result = fit_and_evaluate(scenes, seed=5, horizon_seconds=0.25, window_limit=2, iterations=1)
    assert result["held_out"]["lab-b"]["constant_velocity"]["matched_samples"] > 0
    with pytest.raises(ValueError, match="each trial and source"):
        prepare_fit([train], [train], tmp_path / "duplicate")


def test_replay_labels_validate_with_pilot_manifest(tmp_path, venue_path):
    pytest.importorskip("cv2")
    from scripts.prepare_pilot import load_pilot_inputs

    source = tmp_path / "lab.txt"
    source.write_text("7 16 -80 50 170\n7 32 50 70 170\n", encoding="utf-8")
    label_path = prepare_replay(source, venue_path, 16, 32, tmp_path / "reference")
    clip_path = tmp_path / "fixture.wmv"
    clip_path.write_bytes(b"Input-path validation fixture.")
    calibration = tmp_path / "calibration.json"
    calibration.write_text(json.dumps({
        "grid_width": 8,
        "grid_height": 5,
        "camera_id": "synthetic",
        "frame_size": [80, 50],
        "reference_points_img": [[0, 0], [80, 0], [80, 50], [0, 50]],
        "reference_points_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "coverage_polygon_grid": [[0, 0], [8, 0], [8, 5], [0, 5]],
        "check_points_img": [[20, 30]],
        "check_points_grid": [[2, 3]],
    }), encoding="utf-8")
    manifest = tmp_path / "pilot.json"
    manifest.write_text(json.dumps({
        "venue": venue_path.name, "calibration": calibration.name, "video": clip_path.name,
        "reference_label": "Synthetic HERMES format fixture", "cuts": [0],
        "step": 1, "horizons": [1], "annotations": str(label_path.relative_to(tmp_path)),
    }), encoding="utf-8")
    bundle = load_pilot_inputs(manifest)
    assert bundle.describe()["nominal_cut_horizon_reference_matches"] == {"1": 1}
    assert bundle.annotations[1][0].x == 2.5


@pytest.mark.parametrize(("rows", "message"), [
    ("#fps: 20\n7 0 0 0 170\n", "16 fps"),
    ("#unit: m\n7 0 0 0 170\n", "coordinate unit"),
    ("7 0 0 0 nan\n", "finite positions"),
    ("7 0 0 0 170\n7 0 1 2 170\n", "duplicate frame/person"),
])
def test_rejects_invalid_archive_measurements(tmp_path, rows, message):
    source = tmp_path / "lab.txt"
    source.write_text(rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_tracks(source)


def test_zenodo_bottleneck_archive_preserves_the_width_split_and_source(tmp_path, monkeypatch):
    nested = BytesIO()
    with ZipFile(nested, "w") as tracks:
        for width_cm in (70, 95, 120, 180):
            tracks.writestr(f"uo-180-{width_cm:03d}.txt", f"7 10 {width_cm} 200 170\n")
    archive = tmp_path / "Pedestrian_Trajectories.zip"
    with ZipFile(archive, "w") as study:
        study.writestr("Bottleneck_Data.zip", nested.getvalue())
    monkeypatch.setattr(prepare_hermes, "ZENODO_ZIP_MD5", md5(archive.read_bytes()).hexdigest())
    manifest = prepare_hermes.prepare_zenodo_fit(archive, tmp_path / "fit")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["dataset"]["source"] == prepare_hermes.ZENODO_RECORD
    assert data["dataset"]["source_coordinate_unit"] == "cm"
    scenes = load_trajectory_scenes(manifest)
    assert [(scene.scene_id, scene.split) for scene in scenes] == [
        ("uo-180-095", "train"), ("uo-180-120", "train"),
        ("uo-180-070", "test"), ("uo-180-180", "test"),
    ]
    assert scenes[-1].frames[10][7] == pytest.approx((1.8, 2.0))


def test_zenodo_archive_rejects_checksum_mismatch_without_writing(tmp_path):
    archive = tmp_path / "Pedestrian_Trajectories.zip"
    archive.write_bytes(b"truncated download")
    output = tmp_path / "fit"
    with pytest.raises(ValueError, match="checksum"):
        prepare_hermes.prepare_zenodo_fit(archive, output)
    assert not output.exists()
