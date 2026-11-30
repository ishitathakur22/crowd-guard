from types import SimpleNamespace

from backend.observations import ObservationFrame, ObservationPerson
from backend.simulation import SimulationEngine
from backend.venue import VenueLayout


NORTH = ((0, 0), (6, 0), (6, 6), (0, 6))
EAST = ((4, 0), (10, 0), (10, 6), (4, 6))


def make_engine(monkeypatch):
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr("backend.simulation.time", clock)
    venue = VenueLayout.from_dict({
        "width": 10, "height": 6, "walls": [[4, 1]],
        "gates": [{"id": "west", "position": [0, 1], "line": [[0, 0], [0, 2]], "inward": [1, 0]}],
        "exits": [[9, 2]],
    })
    engine = SimulationEngine(venue=venue, seed=42, observation_max_age_sec=1)
    engine.configure_camera_priority(("north", "east"))
    engine.physics_substeps = 0
    engine.prediction_engine.horizon_minutes = 0.02
    engine.prediction_engine.snapshot_interval_sec = 0.5
    return engine, clock


def frame(camera, people=(), *, session="shared", sequence=0, captured_at=1000.0, received_at=100.0,
          revision="measured", source="camera"):
    return ObservationFrame(
        source, camera, session, sequence, captured_at, received_at, tuple(people),
        calibration_revision=revision, coverage=NORTH if camera == "north" else EAST,
    )


def cameras(state):
    return {item["camera_id"]: item for item in state["observation"]["cameras"]}


def test_exclusive_coverage_counts_overlap_once_without_merging_people(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("east", (
        ObservationPerson(4.2, 2.2, 8), ObservationPerson(8.2, 2.2, 5),
    )))
    assert engine.ingest_multi_observation(frame("north", (
        ObservationPerson(4.2, 2.2, 5), ObservationPerson(4.4, 2.2, 7),
        ObservationPerson(4.7, 2.2, 7), ObservationPerson(4.2, 1.2, 9),
    )))
    engine.update()

    state, heatmap = engine.get_snapshot_pair()
    assert state["observation"] == heatmap["observation"]
    assert state["observation"]["active_camera_count"] == 2
    assert state["observation"]["observed_count"] == 3
    assert state["forecast_source"] == "observed"
    assert cameras(state)["north"]["owned_cells"] == 35
    assert cameras(state)["east"]["owned_cells"] == 24
    assert cameras(state)["north"]["observed_count"] == 2
    assert cameras(state)["east"]["observed_count"] == 1
    assert len({row["track_id"] for row in state["real_agents"]}) == 3
    assert engine.combined_density()[2, 4] == 2
    assert engine.combined_density()[2, 8] == 1
    assert engine.combined_density()[1, 4] == 0


def test_expiry_hands_overlap_to_fresh_camera_and_invalidates_old_forecast(monkeypatch):
    engine, clock = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("north", received_at=99.5))
    assert engine.ingest_multi_observation(frame("east", (ObservationPerson(4.2, 2.2, 5),)))
    engine.update()
    before = engine.get_state()
    assert before["observation"]["observed_count"] == 0
    assert before["predictions"]

    clock.now = 100.75
    overshot = engine.get_state()
    assert overshot["observation"]["active_camera_count"] == 1
    assert overshot["observation"]["status"] == "unavailable"
    assert not overshot["predictions"]
    assert cameras(overshot)["north"]["status"] == "stale"
    assert cameras(overshot)["east"]["status"] == "fresh"

    engine.update()
    state = engine.get_state()
    assert state["observation"]["status"] == "fresh"
    assert state["observation"]["observed_count"] == 1
    assert state["observation"]["session_id"] != before["observation"]["session_id"]
    assert state["forecast_source"] == "mixed"
    assert state["predictions"]
    assert cameras(state)["east"]["owned_cells"] == 35
    assert state["real_agents"][0]["camera_id"] == "east"


def test_session_and_sequence_checks_are_scoped_by_camera(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    assert not engine.ingest_multi_observation(frame("unknown"))
    assert not engine.ingest_multi_observation(frame("north", source="replay"))
    assert not engine.ingest_multi_observation(frame("north", revision=None))
    assert not engine.ingest_observation(frame("north"))
    assert engine.ingest_multi_observation(frame("north"))
    assert engine.ingest_multi_observation(frame("east"))
    assert not engine.ingest_multi_observation(frame("north"))
    assert not engine.ingest_multi_observation(frame("north", sequence=1, revision="changed"))
    assert not engine.ingest_multi_observation(frame("north", session="older", captured_at=999))
    assert not engine.clear_multi_observation("north", "other-session")
    assert engine.clear_multi_observation("north", "shared")
    assert not engine.ingest_multi_observation(frame("north", sequence=2))
    assert engine.ingest_multi_observation(frame("east", sequence=2))
    engine.update()
    assert engine.get_state()["observation"]["active_camera_count"] == 1
    assert cameras(engine.get_state())["north"]["status"] == "unavailable"
    assert cameras(engine.get_state())["east"]["status"] == "fresh"
    assert engine.ingest_multi_observation(frame("north", session="reconnected", captured_at=1000.1))
    assert not engine.clear_multi_observation("north", "shared")
    engine.update()
    assert engine.get_state()["observation"]["active_camera_count"] == 2


def test_fresh_replacement_does_not_extend_the_age_of_a_published_snapshot(monkeypatch):
    engine, clock = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("north", (ObservationPerson(3.2, 2.2),)))
    engine.update()
    clock.now = 101.1
    assert engine.ingest_multi_observation(frame("north", sequence=1, captured_at=1001.1, received_at=101.1))
    assert engine.get_state()["observation"]["status"] == "unavailable"
    assert not engine.get_state()["real_agents"]
    engine.update()
    assert engine.get_state()["observation"]["status"] == "fresh"
    assert engine.get_state()["observation"]["observed_count"] == 0


def test_crossing_between_views_keeps_the_venue_id_across_different_local_ids(monkeypatch):
    engine, clock = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("north", (ObservationPerson(5.6, 2.5, 7),)))
    engine.update()
    original, = engine.get_state()["real_agents"]

    clock.now = 100.4
    assert engine.ingest_multi_observation(frame("north", sequence=1, captured_at=1000.4, received_at=100.4))
    assert engine.ingest_multi_observation(frame("east", (ObservationPerson(6.1, 2.5, 88),),
                                                 captured_at=1000.4, received_at=100.4))
    engine.update()
    arrived, = engine.get_state()["real_agents"]
    assert arrived["camera_id"] == "east" and arrived["camera_track_id"] == 88
    assert arrived["track_id"] == original["track_id"]
    assert arrived["id"] == original["id"]


def test_linked_aliases_on_either_side_of_overlap_seam_count_once(monkeypatch):
    engine, _ = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("north", (ObservationPerson(5.9, 2.5, 7),)))
    assert engine.ingest_multi_observation(frame("east", (ObservationPerson(6.1, 2.5, 88),)))
    engine.update()
    state = engine.get_state()
    assert state["observation"]["observed_count"] == 1
    assert cameras(state)["north"]["observed_count"] == 1
    assert cameras(state)["east"]["observed_count"] == 0
    assert engine.combined_density()[2, 6] == 0


def test_short_geometric_handoff_cannot_cross_a_wall(monkeypatch):
    engine, clock = make_engine(monkeypatch)
    assert engine.ingest_multi_observation(frame("north", (ObservationPerson(3.9, 1.5, 7),)))
    engine.update()
    original, = engine.get_state()["real_agents"]

    clock.now = 100.9
    assert engine.clear_multi_observation("north", "shared")
    assert engine.ingest_multi_observation(frame("east", (ObservationPerson(5.1, 1.5, 88),),
                                                 captured_at=1000.9, received_at=100.9))
    engine.update()
    arrived, = engine.get_state()["real_agents"]
    assert arrived["track_id"] != original["track_id"]
