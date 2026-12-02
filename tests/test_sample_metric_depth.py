import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from scripts import sample_metric_depth
from scripts.eval_metric_depth import validate_sample
from test_metric_depth import inputs


def test_export_preserves_reference_and_model_provenance(inputs, tmp_path, monkeypatch):
    config, _model, metadata, _calibration = inputs
    data = {
        "camera_id": "north", "frame_size": [100, 60], "grid_width": 10, "grid_height": 6,
        "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
        "reference_points_grid": [[0, 6], [10, 6], [10, 0], [0, 0]],
        "coverage_polygon_grid": [[0, 0], [10, 0], [10, 6], [0, 6]],
    }
    # Use the exact revision produced from the independently stored calibration.
    measured = sample_metric_depth.CameraCalibration.from_data(data, (10, 6))
    metadata["calibration_revision"] = measured.revision
    config.write_text(json.dumps(metadata), encoding="utf-8")
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps(data), encoding="utf-8")
    image = tmp_path / "fixture.png"
    red = np.zeros((60, 100, 3), dtype=np.uint8)
    red[:, :, 2] = 255
    assert cv2.imwrite(str(image), red)
    references = tmp_path / "references.jsonl"
    marked = [{"pixel": [20, 30], "reference_grid": [1.99, 3.01]},
              {"pixel": [100, 30], "reference_grid": None}]
    references.write_text("".join(json.dumps(row) + "\n" for row in marked), encoding="utf-8")

    output = tmp_path / "output.jsonl"
    monkeypatch.setattr("sys.argv", ["sample_metric_depth.py", "--image", str(image), "--references", str(references),
                                    "--calibration", str(calibration_path), "--depth-config", str(config),
                                    "--out", str(output)])
    sample_metric_depth.main()
    original = output.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in original.splitlines()]
    for row, marked_point in zip(rows, marked, strict=True):
        validate_sample(row)
        assert row["reference_grid"] == marked_point["reference_grid"]
        assert row["provenance"]["model_sha256"] == metadata["model_sha256"]
        assert row["provenance"]["device"] == "cpu"
    assert rows[0]["depth_m"] == pytest.approx(5)
    assert rows[1]["depth_m"] is None
    with pytest.raises(SystemExit) as error:
        sample_metric_depth.main()
    assert error.value.code == 2
    assert output.read_text(encoding="utf-8") == original
