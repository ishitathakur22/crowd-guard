from types import SimpleNamespace

import numpy as np

from backend.ingress import MeasuredGateArrivals
from backend.models import Agent, Point
from backend.observations import ObservationFrame, ObservationPerson
from backend.physics_parameters import SFMParameters
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout


FULL = ((0, 0), (10, 0), (10, 6), (0, 6))
LEFT = ((0, 0), (5, 0), (5, 6), (0, 6))


def _engine(**kwargs):
    venue = VenueLayout.from_dict({
        "width": 10, "height": 6, "walls": [[4, 1]],
        "gates": [
            {"id": "north", "position": [0, 1], "line": [[0, 0], [0, 2]], "inward": [1, 0]},
            {"id": "south", "position": [0, 5], "line": [[0, 4], [0, 6]], "inward": [1, 0]},
        ],
        "exits": [[9, 2]],
    })
    engine = SimulationEngine(venue=venue, seed=42, **kwargs)
    engine.physics_substeps = 0
    engine.prediction_engine.horizon_minutes = 0.02
    engine.prediction_engine.snapshot_interval_sec = 0.5
    engine.prediction_engine.turnover_scale = 0
    return engine


def _frame(people=(), *, polygon=FULL, captured_at=10.0, received_at=100.0,
           sequence=0, session="one", calibration="v1", capture_monotonic=None):
    return ObservationFrame(
        "replay", "fixed-camera", session, sequence, captured_at, received_at,
        people, calibration_revision=calibration, coverage=polygon,
        capture_monotonic=capture_monotonic,
    )


def _clock(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr("backend.simulation.time", clock)
    return clock


def test_partial_fusion_replaces_counts_and_masks_walls(monkeypatch):
    _clock(monkeypatch)
    e = _engine()
    goal = Point(x=9, y=2)
    e.agents = [
        Agent(id=1, pos=Point(x=2.5, y=3.5), goal=goal),
        Agent(id=2, pos=Point(x=6.5, y=3.5), goal=goal),
    ]
    assert e.ingest_observation(_frame((
        ObservationPerson(2.5, 3.5, 12), ObservationPerson(2.7, 3.7, 12),
        ObservationPerson(4.5, 1.5, 13), ObservationPerson(6.5, 3.5, 14),
        ObservationPerson(-0.4, 0.5, 15),
    ), polygon=LEFT))
    e.update()

    field = e.combined_density()
    assert field.shape == (6, 10)
    assert field[3, 2] == field[3, 6] == 1
    assert field[1, 4] == 0
    assert field.sum() == 2
    state, heatmap = e.get_snapshot_pair()
    assert state["forecast_source"] == "mixed"
    assert state["observation"]["observed_count"] == 1
    assert state["observation"]["coverage"][1][4] is False
    assert heatmap["observation"] is state["observation"]


def test_camera_only_forecast_and_fresh_zero_preserve_seed_provenance(monkeypatch):
    _clock(monkeypatch)
    e = _engine()
    e.prediction_engine.spatial_model = "particles"
    assert e.ingest_observation(_frame((ObservationPerson(3.2, 2.2, 1),)))
    e.update()
    state = e.get_state()
    assert state["total_agents"] == 0
    assert state["forecast_source"] == "observed"
    assert state["predictions"]
    assert e.prediction_engine.last_forecast_grids[0][1][2, 3] == 1
    assert e.ingest_observation(_frame(sequence=1, captured_at=10.5))
    e.update()
    state = e.get_state()
    assert state["observation"]["status"] == "fresh"
    assert state["observation"]["observed_count"] == 0
    assert state["real_agents"] == []
    assert state["forecast_observation"]["sequence"] == 0
    e.prediction_interval = 1
    e.update()
    assert e.get_state()["forecast_observation"]["sequence"] == 1
    assert not e.prediction_engine.last_forecast_grids[0][1].any()


def test_expiration_and_reconnect_invalidate_previously_published_density(monkeypatch):
    clock = _clock(monkeypatch)
    e = _engine(observation_max_age_sec=1.0)
    person = ObservationPerson(3.1, 2.1)
    assert e.ingest_observation(_frame((person,), capture_monotonic=99.5))
    e.update()
    assert e.get_state()["observation"]["status"] == "fresh"
    clock.now = 100.75
    state = e.get_state()
    assert state["observation"]["status"] == "stale"
    assert state["predictions"] == state["forecast_warnings"] == state["real_agents"] == []
    assert e.get_heatmap_data()["heatmap"] == []
    e.update()
    assert e.get_state()["observation"]["fallback_reason"] == "frame_stale"
    assert e.ingest_observation(_frame((person,), session="two", received_at=101))
    clock.now = 101
    e.update()
    assert e.get_state()["forecast_observation"]["session_id"] == "two"
    e.clear_observation("one")
    assert e.get_state()["observation"]["status"] == "fresh"
    e.clear_observation("two")
    assert e.get_state()["observation"]["fallback_reason"] == "stream_unavailable"
    assert not e.ingest_observation(_frame((person,), session="two", sequence=1, received_at=101))


def test_replay_clock_controls_gate_arrivals_without_resampling_same_frame(monkeypatch):
    _clock(monkeypatch)
    profile = MeasuredGateArrivals("fixture", {"south": [
        {"start_sec": 10, "end_sec": 11, "count": 80},
    ]})
    e = _engine(measured_arrivals=profile)
    assert e.ingest_observation(_frame())
    e.update()
    assert not e.agents
    assert e.prediction_engine.last_forecast_grids[0][1][5, 0] > 0
    assert e.prediction_engine.last_forecast_grids[0][1][1, 0] == 0
    assert e.ingest_observation(_frame(captured_at=10.5, sequence=1))
    e.update()
    north, south = e.gate_objects
    arrived = south.agents_passed + south.queue_length
    assert arrived > 0 and north.queue_length + north.agents_passed == 0
    e.update()
    assert south.agents_passed + south.queue_length == arrived


def test_measured_provider_can_forecast_ingress_from_an_empty_simulation():
    profile = MeasuredGateArrivals("fixture", {"gate_4": [
        {"start_sec": 0, "end_sec": 2, "count": 100},
    ]})
    engine = SimulationEngine(seed=42, measured_arrivals=profile)
    engine.auto_ingress = False
    engine.prediction_interval = 1
    engine.prediction_engine.horizon_minutes = 0.02
    engine.prediction_engine.snapshot_interval_sec = 0.5
    engine.prediction_engine.turnover_scale = 0
    engine.update()
    assert not engine.agents
    field = engine.prediction_engine.last_forecast_grids[0][1]
    assert field[26, 0] > 0 and field[2, 0] == 0


def test_shadow_gate_advisory_keeps_measured_mass_and_cannot_act(monkeypatch):
    _clock(monkeypatch)
    e = _engine(sfm_parameters=SFMParameters(B=0.2, desired_speed_mean=1.8))
    assert e.sfm.grid_width == 10 and e.sfm.grid_height == 6
    assert e.sfm.B == 0.2
    assert e.spawn_agents(1, gate_idx=0) == 1
    assert e.agents[0].desired_speed == 1.8
    assert e.ingest_observation(_frame(tuple(ObservationPerson(3.2, 2.2, i) for i in range(40))))
    e.update()
    state = e.get_state()
    assert state["observation"]["shadow_mode"] is True
    assert not e.actuate_gate("north", "CLOSE")
    assert not e.divert_gate("north", "south", 40)
    assert all(gate.status == "OPEN" for gate in e.gate_objects)
    assert state["gate_advisories"][0]["source"] == "observed"
    warning = state["forecast_warnings"][0]
    assert warning["current_breach"]
    assert warning["source"] == "observed"
    assert warning["p_exceed"] is None
    assert (warning["cell_x"], warning["cell_y"]) != (4, 1)
    assert np.sum(e.prediction_engine.last_forecast_grids[0][1]) == 40
