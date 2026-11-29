"""Verify scene splits, seeded training, and profiles with synthetic tracks."""

from dataclasses import FrozenInstanceError, replace
import json
import sys

import numpy as np
import pytest

from backend.datasets import load_trajectory_scenes
from backend.models import Agent, Point
from backend.physics import SocialForceModel
from backend.physics_parameters import DEFAULT_SFM
from backend.physics_scalar import SocialForceModel as ScalarSFM
from scripts import fit_sfm


def _manifest(path, held_out_speed=0.9):
    scenes = []
    for label, split, speed in (("a", "train", 0.9), ("b", "test", held_out_speed)):
        filename = f"{label}.csv"
        rows = ["frame,id,x,y"]
        for frame in range(12):
            x = -1.0 + speed * frame / 5
            rows.append(f"{frame},11,{x},3")
            if frame < 5:
                rows.append(f"{frame},27,{x},8")
            if frame >= 2:
                rows.append(f"{frame},90,{x},5")
        (path / filename).write_text("\n".join(rows), encoding="utf-8")
        scenes.append({"id": label, "split": split, "source": f"synthetic/{label}",
                       "trajectories": filename, "fps": 5, "bounds": [-3, 0, 12, 10],
                       "exits": []})
    manifest = path / "manifest.json"
    manifest.write_text(json.dumps({"units": "metres", "scenes": scenes}), encoding="utf-8")
    return manifest


def test_loader_rejects_duplicate_track_and_shared_file(tmp_path):
    manifest = _manifest(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["scenes"][1]["trajectories"] = "a.csv"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="may only be assigned to one scene"):
        load_trajectory_scenes(manifest)
    manifest = _manifest(tmp_path)
    with (tmp_path / "a.csv").open("a", encoding="utf-8") as stream:
        stream.write("\n0,11,1,1\n")
    with pytest.raises(ValueError, match="duplicate frame/id"):
        load_trajectory_scenes(manifest)


def test_window_membership_comes_from_precut_frames(tmp_path):
    scene = load_trajectory_scenes(_manifest(tmp_path))[0]
    window = fit_sfm._prepare_scene(scene, 1.0, 1, 443)[0]
    assert window.people == (11, 27)
    assert sorted(window.observations[0]) == [11, 27]
    assert sorted(window.observations[-1]) == [11]
    np.testing.assert_allclose(window.vel[:, 0], [0.9, 0.9])


def test_seeded_fit_uses_training_scenes_only(tmp_path):
    options = dict(seed=443, horizon_seconds=1.0, window_limit=2, iterations=1)
    first = fit_sfm.fit_and_evaluate(load_trajectory_scenes(_manifest(tmp_path)), **options)
    changed_test = load_trajectory_scenes(_manifest(tmp_path, held_out_speed=1.5))
    second = fit_sfm.fit_and_evaluate(changed_test, **options)
    assert first["parameters"] == second["parameters"]
    assert first["train_ade_m"]["fitted"] < first["train_ade_m"]["default"]
    reports = first["held_out"]["b"]
    assert reports["constant_velocity"]["ade_m"] == pytest.approx(0.0)
    assert reports["fitted_sfm"]["fde_m"] < reports["default_sfm"]["fde_m"]
    assert reports["constant_velocity"]["exit_curve_mae_people"] is None
    assert reports["constant_velocity"]["final_matched_tracks"] == 3
    assert first == fit_sfm.fit_and_evaluate(
        load_trajectory_scenes(_manifest(tmp_path)), **options
    )
    with pytest.raises(ValueError, match="observed contact"):
        fit_sfm.fit_and_evaluate(changed_test, **options, fit_contact=True)


def test_cli_writes_and_reuses_report(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path)
    output = tmp_path / "report.json"
    args = [str(manifest), "--output", str(output), "--iterations", "1",
            "--window-limit", "2", "--horizon-seconds", "1", "--fit-angular"]
    monkeypatch.setattr(sys, "argv", ["fit_sfm.py", *args])
    fit_sfm.main()
    first = output.read_bytes()
    result = json.loads(first)
    assert [scene["split"] for scene in result["provenance"]["scenes"]] == ["train", "test"]
    assert len(result["provenance"]["manifest_sha256"]) == 64
    assert result["provenance"]["options"]["fit_angular"]
    assert result["search_bounds"]["rear_force_weight"] == [0.0, 1.0]

    monkeypatch.setattr(sys, "argv", ["fit_sfm.py", *args, "--reuse"])
    fit_sfm.main()
    assert output.read_bytes() == first
    assert "Reused matching report" in capsys.readouterr().out


def test_custom_profile_applies_equally_to_both_force_models():
    with pytest.raises(FrozenInstanceError):
        DEFAULT_SFM.B = 0.25
    with pytest.raises(ValueError, match="positive"):
        replace(DEFAULT_SFM, tau=0.0)

    profile = replace(DEFAULT_SFM, A=1600.0, B=0.23, tau=0.73, k=3200.0, kappa=4900.0)
    crowd = [
        Agent(id=index, pos=Point(x=x, y=5), vel=Point(x=0, y=0.1 * index),
              goal=Point(x=10, y=5))
        for index, x in enumerate((2.0, 2.5, 5.1, 11.3))
    ]
    fast = SocialForceModel(parameters=profile).calculate_forces(crowd, [])
    scalar = ScalarSFM(parameters=profile).calculate_forces(crowd, [])
    default = SocialForceModel().calculate_forces(crowd, [])
    np.testing.assert_allclose(fast, scalar, rtol=1e-10, atol=1e-10)
    assert not np.allclose(fast, default)
