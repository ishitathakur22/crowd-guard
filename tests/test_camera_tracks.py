from backend.camera_tracks import CameraTrackAssociator, TrackSample


def sample(camera, key, x, stamp, y=2.0):
    return TrackSample(camera, key, x, y, stamp)


def test_unambiguous_overlapping_tracks_share_an_id_across_three_views():
    tracker = CameraTrackAssociator()
    north = sample("north", "n-1", 4.0, 1.0)
    east = sample("east", "e-5", 4.1, 1.08)
    west = sample("west", "w-2", 4.3, 1.12)

    ids = tracker.associate([west, north, east], 1.15)
    assert set(ids) == {"n-1", "e-5", "w-2"}
    venue_id = ids["n-1"]
    assert set(ids.values()) == {venue_id}

    east = sample("east", "e-5", 4.7, 1.5)
    assert tracker.associate([east], 1.5) == {"e-5": venue_id}


def test_recent_sequential_handoff_respects_speed_time_and_topology_gates():
    tracker = CameraTrackAssociator()
    north = sample("north", "n-1", 3.7, 1.0)
    first = tracker.associate([north], 1.0)["n-1"]
    east = sample("east", "e-5", 4.5, 1.6)
    linked = []

    def adjacent(old, new, simultaneous):
        linked.append((old.key, new.key, simultaneous))
        return (old.camera_id, new.camera_id) == ("north", "east")

    assert tracker.associate([east], 1.6, can_link=adjacent)["e-5"] == first
    assert linked == [("n-1", "e-5", False)]

    far = sample("west", "w-1", 5.9, 1.7)
    assert tracker.associate([far], 1.7)["w-1"] != first
    late = sample("south", "s-1", 4.5, 3.2)
    assert tracker.associate([late], 3.2)["s-1"] != first


def test_topology_can_reject_simultaneous_aliases():
    tracker = CameraTrackAssociator()
    north = sample("north", "n-1", 4.0, 1.0)
    east = sample("east", "e-1", 4.1, 1.1)
    ids = tracker.associate([north, east], 1.1, can_link=lambda old, new, simultaneous: not simultaneous)
    assert ids["n-1"] != ids["e-1"]


def test_competing_tracks_and_indirect_neighbor_chains_are_kept_separate():
    tracker = CameraTrackAssociator()
    crowd = [sample("north", "n-1", 4.0, 1.0), sample("north", "n-2", 4.4, 1.0),
             sample("east", "e-1", 4.2, 1.0)]
    assert len(set(tracker.associate(crowd, 1.0).values())) == 3

    tracker = CameraTrackAssociator()
    chain = [sample("north", "n-1", 4.0, 1.0), sample("east", "e-1", 4.5, 1.0),
             sample("west", "w-1", 5.0, 1.0)]
    assert len(set(tracker.associate(chain, 1.0).values())) == 3


def test_existing_ids_are_never_merged_and_same_camera_tracks_are_distinct():
    tracker = CameraTrackAssociator()
    first = tracker.associate([sample("north", "n-1", 3.0, 1.0), sample("east", "e-1", 5.0, 1.0)], 1.0)
    assert first["n-1"] != first["e-1"]

    second = tracker.associate([sample("north", "n-1", 4.0, 1.7), sample("east", "e-1", 4.0, 1.7),
                                sample("east", "e-2", 4.2, 1.7)], 1.7)
    assert second["n-1"] == first["n-1"] and second["e-1"] == first["e-1"]
    assert second["e-2"] != second["e-1"]


def test_repeated_frames_do_not_refresh_handoff_or_alias_retention():
    tracker = CameraTrackAssociator()
    north = sample("north", "n-1", 4.0, 1.0)
    first = tracker.associate([north], 1.0)["n-1"]
    assert tracker.associate([north], 2.8) == {"n-1": first}
    assert tracker.associate([], 3.01) == {}
    east = sample("east", "e-1", 4.1, 3.05)
    assert tracker.associate([east], 3.05)["e-1"] != first
    assert tracker.associate([sample("north", "n-1", 4.0, 3.1)], 3.1)["n-1"] != first


def test_contradictory_simultaneous_locations_split_an_alias_without_merging_ids():
    tracker = CameraTrackAssociator()
    first = tracker.associate([sample("north", "n-1", 4.0, 1.0), sample("east", "e-1", 4.2, 1.0)], 1.0)
    assert first["n-1"] == first["e-1"]

    second = tracker.associate([sample("east", "e-1", 5.5, 1.2), sample("north", "n-1", 4.0, 1.2)], 1.2)
    assert len(set(second.values())) == 2 and first["n-1"] in second.values()
    third = tracker.associate([sample("east", "e-1", 4.2, 1.4), sample("north", "n-1", 4.0, 1.4)], 1.4)
    assert second == third
