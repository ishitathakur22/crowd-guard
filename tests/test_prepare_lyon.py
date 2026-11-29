"""Exercise Lyon conversion and scene provenance on generated tracks."""

import json

import pytest

from backend.datasets import load_trajectory_scenes
from scripts.prepare_lyon import prepare_manifest, read_tracks


def _write_tracks(path, data, site="Pont_Morand"):
    path = path / f"{site}_trajs.txt"
    path.write_text("ped_no;group_no;time;x;y;theta\n" + data, encoding="utf-8")
    return path


def test_lyon_tracks_preserve_recorded_frames_and_metres(tmp_path):
    path = _write_tracks(tmp_path, "7;5;174.2;-1.24;0.9;0\n4;5;174.0;-1.39;1.1;0\n")
    assert read_tracks(path) == {(1742, 7): (-1.24, 0.9), (1740, 4): (-1.39, 1.1)}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("7;5;1.005;0;1;0\n", "0.1 s frame interval"),
        ("7;5;1.0;0;NaN;0\n", "positions must be finite"),
        ("7;5;1.0;0;1;0\n7;5;1.0;0;1;0\n", "duplicate frame and person ID"),
    ],
)
def test_lyon_tracks_reject_corrupted_samples(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        read_tracks(_write_tracks(tmp_path, data))


def test_lyon_excerpts_keep_disjoint_location_split_and_provenance(tmp_path):
    data = "4;5;174.1;0;1;0\n7;5;174.1;1;1;0\n4;5;174.0;0;1;0\n"
    _write_tracks(tmp_path, data)
    _write_tracks(tmp_path, data.replace("174.", "270."), "Bellecour")
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="archive checksum"):
        prepare_manifest(tmp_path, output)
    assert not output.exists()

    manifest = prepare_manifest(tmp_path, output, excerpts=True)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert metadata["dataset"]["subset"] == "published excerpts"
    first, second = metadata["scenes"]
    assert [(site["id"], site["split"]) for site in (first, second)] == [
        ("pont_morand", "train"), ("bellecour", "test")
    ]
    assert {key: first[key] for key in ("source_rows", "observed_tracks",
                                        "observed_frames", "maximum_people_per_frame")} == {
        "source_rows": 3, "observed_tracks": 2, "observed_frames": 2, "maximum_people_per_frame": 2,
    }
    assert first["source_sha256"] != second["source_sha256"]
    assert "published excerpt" in first["source"]

    scene = load_trajectory_scenes(manifest)[0]
    assert scene.fps == 10
    assert scene.exits == ()
    assert sorted(scene.frames) == [1740, 1741]
    assert scene.frames[1741] == {4: (0.0, 1.0), 7: (1.0, 1.0)}
    with pytest.raises(ValueError, match="new output directory"):
        prepare_manifest(tmp_path, output, excerpts=True)


def test_lyon_excerpts_reject_duplicate_content_across_locations(tmp_path):
    data = "4;5;174.1;0;1;0\n"
    _write_tracks(tmp_path, data)
    _write_tracks(tmp_path, data, "Bellecour")
    with pytest.raises(ValueError, match="duplicate source content"):
        prepare_manifest(tmp_path, tmp_path / "converted", excerpts=True)
