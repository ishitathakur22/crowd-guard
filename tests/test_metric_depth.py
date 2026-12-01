from hashlib import sha256
import json
from struct import pack
import sys
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from backend.vision.calibration import CameraCalibration
from backend.vision import metric_depth
from backend.vision.metric_depth import MetricDepth


def _varint(number):
    result = bytearray()
    while number >= 128:
        result.append(128 | (number & 127))
        number >>= 7
    return result + bytes([number])


def _field(number, value):
    if isinstance(value, int):
        return _varint(number * 8) + _varint(value)
    return _varint(number * 8 + 2) + _varint(len(value)) + value


def _value_info(name, shape):
    dimensions = b"".join(_field(1, _field(1, size)) for size in shape)
    tensor = _field(1, 1) + _field(2, dimensions)
    return _field(1, name) + _field(2, _field(1, tensor))


def _float_initializer(name, shape, values):
    dimensions = b"".join(_field(1, dimension) for dimension in shape)
    return dimensions + _field(2, 1) + _field(8, name) + _field(9, pack(f"<{len(values)}f", *values))


def _depth_onnx(*, extra_graph=b"", input_shape=(1, 3, 4, 8), output_shape=(1, 1, 4, 8)):
    """A 1x1 ONNX convolution returning 4 + normalized red, without an ONNX package dependency."""
    kernel_shape = _field(1, b"kernel_shape") + _field(8, 1) + _field(8, 1) + _field(20, 7)
    convolution = (_field(1, b"image") + _field(1, b"weights") + _field(1, b"bias")
                   + _field(2, b"depth") + _field(4, b"Conv") + _field(5, kernel_shape))
    graph = (_field(1, convolution) + _field(2, b"synthetic_depth")
             + _field(5, _float_initializer(b"weights", (1, 3, 1, 1), (1, 0, 0)))
             + _field(5, _float_initializer(b"bias", (1,), (4,)))
             + _field(11, _value_info(b"image", input_shape)) + _field(12, _value_info(b"depth", output_shape))
             + extra_graph)
    return _field(1, 8) + _field(7, graph) + _field(8, _field(2, 13))


@pytest.fixture
def inputs(tmp_path):
    calibration = CameraCalibration.from_data(
        {"camera_id": "north", "frame_size": [100, 60],
         "reference_points_img": [[0, 0], [100, 0], [100, 60], [0, 60]],
         "reference_points_grid": [[0, 6], [10, 6], [10, 0], [0, 0]],
         "coverage_polygon_grid": [[0, 0], [10, 0], [10, 6], [0, 6]]},
        (10, 6),
    )
    pose = {"format_version": 1, "camera_id": "north", "frame_size": [100, 60],
            "intrinsics_px": {"fx": 50, "fy": 50, "cx": 50, "cy": 30},
            "camera_to_grid_rotation": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
            "camera_origin_grid_m": [5, 3, 5]}
    (tmp_path / "camera.json").write_text(json.dumps(pose), encoding="utf-8")
    model = tmp_path / "depth.onnx"
    weights = _depth_onnx()
    model.write_bytes(weights)
    config = {
        "format_version": 1, "camera_model": "camera.json", "model_path": "depth.onnx",
        "model_sha256": sha256(weights).hexdigest(), "input_size": [8, 4], "floor_tolerance_m": 0.25,
        "calibration_revision": calibration.revision,
    }
    manifest = tmp_path / "depth.json"
    manifest.write_text(json.dumps(config), encoding="utf-8")
    return manifest, model, config, calibration


def test_real_opencv_network_reads_pinned_rgb_map_and_projects_calibrated_points(inputs):
    manifest, _model, config, calibration = inputs
    runtime = MetricDepth.from_file(manifest, calibration, device="cpu")
    runtime.check_model()
    frame = np.zeros((60, 100, 3), dtype=np.uint8)
    frame[:, :50, 2] = 255
    frame[:, 50:, 0] = 255

    depth = runtime.predict(frame)

    assert runtime.model_sha256 == config["model_sha256"]
    assert runtime.device == runtime.requested_device == "cpu"
    assert depth.shape == (60, 100)
    assert depth[30, 20] == pytest.approx(5)
    assert depth[30, 80] == pytest.approx(4)
    assert runtime.point(depth, (20, 30), calibration) == ("projected", (2.0, 3.0))
    assert runtime.point(depth, (20, 30), calibration, {(2, 3)}) == ("outside_walkable_coverage", None)
    assert runtime.point(depth, (80, 30), calibration) == ("outside_floor_tolerance", None)
    assert runtime.point(depth, (100, 30), calibration) == ("missing_depth", None)
    depth[30, 80] = 100
    assert runtime.point(depth, (80, 30), calibration) == ("outside_walkable_coverage", None)


def test_rejects_wrong_frame_map_and_binding(inputs):
    manifest, _model, _config, calibration = inputs
    runtime = MetricDepth.from_file(manifest, calibration, device="cpu")
    with pytest.raises(ValueError, match="matching the measured calibration"):
        runtime.predict(np.ones((20, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="matching the measured calibration"):
        runtime.predict(np.ones((60, 100, 3), dtype=np.float32))
    camera_moved = SimpleNamespace(camera_id="north", frame_size=(100, 60), revision="new-revision")
    depth = np.full((60, 100), np.nan)
    assert runtime.point(depth, (20, 30), calibration) == ("missing_depth", None)
    assert runtime.point(depth[:, :90], (20, 30), calibration) == ("missing_depth", None)
    assert runtime.point(depth, (20, 30), camera_moved) == ("invalid_projection", None)


@pytest.mark.parametrize("change,message", [
    ({"model_sha256": "0" * 64}, "configured SHA-256"),
    ({"input_size": [9, 4]}, "ONNX input shape"),
    ({"input_size": [4_000, 4_000]}, "at most"),
    ({"calibration_revision": "stale"}, "measured calibration revision"),
    ({"model_path": "https://example.invalid/depth.onnx"}, "local file path"),
    ({"model_path": r"\\unavailable\share\depth.onnx"}, "local file path"),
])
def test_rejects_invalid_configuration_before_native_import(inputs, monkeypatch, change, message):
    manifest, _model, config, calibration = inputs
    manifest.write_text(json.dumps({**config, **change}), encoding="utf-8")
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda *_: pytest.fail("native ONNX import was attempted"))
    with pytest.raises(ValueError, match=message):
        MetricDepth.from_file(manifest, calibration)


@pytest.mark.parametrize("extra_graph", [
    _field(5, _field(13, _field(1, b"location") + _field(2, b"weights.bin"))),
    _field(1, _field(5, _field(6, _field(15, _field(1, _field(14, 1)))))),
])
def test_external_tensor_data_is_rejected_even_with_the_matching_hash(inputs, monkeypatch, extra_graph):
    manifest, model, config, calibration = inputs
    weights = _depth_onnx(extra_graph=extra_graph)
    model.write_bytes(weights)
    manifest.write_text(json.dumps({**config, "model_sha256": sha256(weights).hexdigest()}), encoding="utf-8")
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda *_: pytest.fail("native ONNX import was attempted"))
    with pytest.raises(ValueError, match="embed all tensor data"):
        MetricDepth.from_file(manifest, calibration)


def test_wrong_single_channel_map_is_rejected_before_import(inputs, monkeypatch):
    manifest, model, config, calibration = inputs
    weights = _depth_onnx(output_shape=(1, 3, 4, 8))
    model.write_bytes(weights)
    manifest.write_text(json.dumps({**config, "model_sha256": sha256(weights).hexdigest()}), encoding="utf-8")
    monkeypatch.setattr(cv2.dnn, "readNetFromONNX", lambda *_: pytest.fail("native ONNX import was attempted"))
    with pytest.raises(ValueError, match="ONNX output shape"):
        MetricDepth.from_file(manifest, calibration)


def test_explicit_cuda_checks_provider_and_preserves_pinned_model_bytes(inputs, monkeypatch):
    manifest, model, _config, calibration = inputs
    entries = {}
    options = SimpleNamespace(add_session_config_entry=entries.__setitem__)
    calls = []

    def run(outputs, arguments):
        assert outputs == ["depth"]
        blob = arguments["image"]
        assert blob.shape == (1, 3, 4, 8) and blob.dtype == np.float32
        calls.append("run")
        return [blob[:, :1] + 4]

    def create_session(weights, *, sess_options, providers):
        assert weights == model.read_bytes() and sess_options is options
        assert entries == {"session.disable_cpu_ep_fallback": "1"}
        assert providers == [("CUDAExecutionProvider", {"device_id": 2, "use_tf32": "0",
                                                        "cudnn_conv_algo_search": "HEURISTIC"})]
        return SimpleNamespace(
            get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
            disable_fallback=lambda: calls.append("fallback disabled"),
            get_inputs=lambda: [SimpleNamespace(name="image")], get_outputs=lambda: [SimpleNamespace(name="depth")],
            run=run,
        )

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider"],
        preload_dlls=lambda *, directory: calls.append(directory),
        SessionOptions=lambda: options,
        InferenceSession=create_session,
    ))
    monkeypatch.setattr(metric_depth, "_cpu_runner", lambda _weights: pytest.fail("explicit CUDA tried CPU"))
    runtime = MetricDepth.from_file(manifest, calibration, device=" CUDA:2 ")
    frame = np.zeros((60, 100, 3), dtype=np.uint8)
    frame[:, :50, 2] = 255
    depth = runtime.predict(frame)

    assert runtime.device == runtime.requested_device == "cuda:2"
    assert depth[30, 20] == pytest.approx(5)
    assert calls == ["", "fallback disabled", "run", "run"]


def test_explicit_cuda_rejects_session_that_silently_substitutes_cpu(inputs, monkeypatch):
    manifest, _model, _config, calibration = inputs
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider"],
        SessionOptions=lambda: SimpleNamespace(add_session_config_entry=lambda *_args: None),
        InferenceSession=lambda *_args, **_options: SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]),
    ))
    monkeypatch.setattr(metric_depth, "_cpu_runner", lambda _weights: pytest.fail("explicit CUDA tried CPU"))

    with pytest.raises(ValueError, match="cuda:0 with CPU operator fallback disabled"):
        MetricDepth.from_file(manifest, calibration, device="cuda")


@pytest.mark.parametrize(("cuda_seconds", "cpu_seconds", "expected_device"), [
    (0.002, 0.005, "cuda:0"), (0.009, 0.003, "cpu"),
])
def test_auto_uses_the_faster_warmed_model_route(inputs, monkeypatch, cuda_seconds, cpu_seconds, expected_device):
    manifest, _model, _config, calibration = inputs
    calls = {"cuda:0": 0, "cpu": 0}

    def runner(device):
        def run(blob):
            calls[device] += 1
            return blob[:, :1] + 4

        return run

    monkeypatch.setattr(metric_depth, "_cuda_runner", lambda _weights, device: runner(device))
    monkeypatch.setattr(metric_depth, "_cpu_runner", lambda _weights: runner("cpu"))
    times = iter([0.0, cuda_seconds] * 3 + [0.0, cpu_seconds] * 3)
    monkeypatch.setattr(metric_depth, "perf_counter", lambda: next(times))
    runtime = MetricDepth.from_file(manifest, calibration)

    assert runtime.requested_device == "auto" and runtime.device == expected_device
    assert runtime.device_timings_ms == {"cuda:0": cuda_seconds * 1000, "cpu": cpu_seconds * 1000}
    assert not runtime.cuda_unavailable_reason
    assert calls == {"cuda:0": 4, "cpu": 4}


def test_auto_reports_cuda_unavailability_and_keeps_working_cpu_path(inputs, monkeypatch):
    manifest, _model, _config, calibration = inputs
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"]))

    runtime = MetricDepth.from_file(manifest, calibration)
    runtime.check_model()

    assert runtime.device == "cpu"
    assert "CUDA execution provider" in runtime.cuda_unavailable_reason
    assert runtime.device_timings_ms == {}
