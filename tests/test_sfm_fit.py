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


def _manifest(path, held_out_speed=0.9, *, interacting=False):
    scenes = []
    for label, split, speed in (("a", "train", 0.9), ("b", "test", held_out_speed)):
        filename = f"{label}.csv"
        rows = ["frame,id,x,y"]
        origin = 3 if split == "train" else 4
        for frame in range(12):
            x = -1.0 + speed * frame / 5
            rows.append(f"{frame},11,{x},{origin}")
            if frame < 5:
                rows.append(f"{frame},27,{x},8")
            if frame >= 2:
                offset = 0.8 if interacting else 2
                rows.append(f"{frame},90,{x},{origin + offset}")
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


def test_loader_rejects_copied_observations_and_shared_capture_group(tmp_path):
    manifest = _manifest(tmp_path)
    records = (tmp_path / "a.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "b.csv").write_text("\n".join((records[0], *reversed(records[1:]))), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate trajectory observations"):
        load_trajectory_scenes(manifest)
    manifest = _manifest(tmp_path)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for scene in data["scenes"]:
        scene["capture_group"] = "same-recording"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="capture_group.*spans train and held-out"):
        load_trajectory_scenes(manifest)


def test_velocity_initialization_uses_only_contiguous_precut_observations(tmp_path):
    scene = load_trajectory_scenes(_manifest(tmp_path))[0]
    frames = {
        1: {11: (1, 1), 90: (2, 2)},
        2: {11: (2, 1)},
        3: {11: (5, 1), 90: (4, 2)},
        4: {11: (6, 1), 90: (5, 2)},
        5: {11: (100, 1), 90: (100, 2)},
    }
    scene = replace(scene, frames=frames)
    windows = fit_sfm._prepare_scene(scene, 0.2, 10, 443, velocity_history_sec=0.6)
    cut = next(window for window in windows if window.cut_frame == 4)
    assert cut.people == (11, 90)
    np.testing.assert_allclose(cut.vel, [[9.0, 0.0], [5.0, 0.0]])


def test_seeded_fit_uses_training_scenes_only(tmp_path):
    options = dict(seed=443, horizon_seconds=1.0, window_limit=2, iterations=1)
    first = fit_sfm.fit_and_evaluate(load_trajectory_scenes(_manifest(tmp_path)), **options)
    changed_test = load_trajectory_scenes(_manifest(tmp_path, held_out_speed=1.5))
    second = fit_sfm.fit_and_evaluate(changed_test, **options)
    assert first["parameters"] == second["parameters"]
    assert first["fixed_parameters"].keys() == {"A", "B"}
    assert first["train_ade_m"]["fitted"] < first["train_ade_m"]["default"]
    reports = first["held_out"]["b"]
    assert reports["constant_velocity"]["ade_m"] == pytest.approx(0.0)
    assert reports["fitted_sfm"]["fde_m"] < reports["default_sfm"]["fde_m"]
    assert reports["constant_velocity"]["exit_curve_mae_people"] is None
    assert reports["constant_velocity"]["final_matched_tracks"] == 3
    aggregate = first["held_out_aggregate"]["fitted_sfm"]
    assert aggregate["ade_m"] == reports["fitted_sfm"]["ade_m"]
    assert aggregate["matched_samples"] == reports["fitted_sfm"]["matched_samples"]
    assert first == fit_sfm.fit_and_evaluate(
        load_trajectory_scenes(_manifest(tmp_path)), **options
    )
    with pytest.raises(ValueError, match="observed contact"):
        fit_sfm.fit_and_evaluate(changed_test, **options, fit_contact=True)
    with pytest.raises(ValueError, match="side or rear neighbor.*training"):
        fit_sfm.fit_and_evaluate(changed_test, **options, fit_angular=True)


def test_interaction_evidence_counts_unique_observed_pair_frames(tmp_path):
    scene = load_trajectory_scenes(_manifest(tmp_path, interacting=True))[0]
    windows = fit_sfm._prepare_scene(scene, 1.0, 10, 443)
    first = fit_sfm._interaction_support(scene, windows)
    assert first["unique_close_pairs"] == 1
    assert first["close_pair_frames"] == first["side_or_rear_pair_frames"] > 0
    assert first["verified_overlap_pair_frames"] == 0
    assert first == fit_sfm._interaction_support(scene, windows + windows)


def test_held_out_overlap_cannot_qualify_training_for_contact_fit(tmp_path):
    train, held_out = load_trajectory_scenes(_manifest(tmp_path, interacting=True))
    overlapping = {
        frame: {person: (x, y - 0.4 if person == 90 else y)
                for person, (x, y) in people.items()}
        for frame, people in held_out.frames.items()
    }
    held_out = replace(held_out, frames=overlapping, contacts_measured=True)
    windows = fit_sfm._prepare_scene(held_out, 1.0, 3, 443)
    assert fit_sfm._interaction_support(held_out, windows)["verified_overlap_pair_frames"] > 0
    with pytest.raises(ValueError, match="training scenes with observed contact"):
        fit_sfm.fit_and_evaluate(
            [train, held_out],
            seed=443, horizon_seconds=1.0, window_limit=3, iterations=1, fit_contact=True,
        )


def test_pooled_fde_requires_common_horizon():
    models = ("default_sfm", "fitted_sfm", "constant_velocity")
    reports = {
        "a": {"horizon_sec": 1.8, **{model: {
            "ade_m": 1.0, "fde_m": 2.0, "matched_samples": 10, "final_matched_tracks": 1,
        } for model in models}},
        "b": {"horizon_sec": 2.0, **{model: {
            "ade_m": 2.0, "fde_m": 3.0, "matched_samples": 30, "final_matched_tracks": 3,
        } for model in models}},
    }
    pooled = fit_sfm._aggregate_held_out(reports)["fitted_sfm"]
    assert pooled == {"ade_m": 1.75, "fde_m": None, "matched_samples": 40, "final_matched_tracks": 4}
    reports["a"]["horizon_sec"] = 2.0
    assert fit_sfm._aggregate_held_out(reports)["fitted_sfm"]["fde_m"] == 2.75


def test_cli_writes_and_reuses_report(tmp_path, monkeypatch, capsys):
    manifest = _manifest(tmp_path, interacting=True)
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
    assert result["training_interaction_support"]["a"]["side_or_rear_pair_frames"] > 0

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
