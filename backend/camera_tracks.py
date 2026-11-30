"""Associate camera-local tracks using only calibrated positions and capture times."""

from collections import defaultdict
from dataclasses import dataclass
from math import floor, hypot


SYNC_WINDOW_SEC = 0.25
SYNC_RADIUS_M = 0.55
SYNC_CONFLICT_RADIUS_M = 1.25
HANDOFF_WINDOW_SEC = 1.5
HANDOFF_POSITION_TOLERANCE_M = 0.35
HANDOFF_MAX_SPEED_M_S = 1.5
HANDOFF_MAX_DISTANCE_M = 1.75
TRACK_TTL_SEC = 2.0


@dataclass(frozen=True)
class TrackSample:
    camera_id: str
    key: str
    x: float
    y: float
    stamp: float


@dataclass(frozen=True)
class _Alias:
    sample: TrackSample
    venue_id: str


def _bucket(sample):
    return (floor(sample.x / HANDOFF_MAX_DISTANCE_M), floor(sample.y / HANDOFF_MAX_DISTANCE_M))


def _nearby(index, sample):
    x, y = _bucket(sample)
    for row in range(y - 1, y + 2):
        for col in range(x - 1, x + 2):
            yield from index.get((col, row), ())


def _within(a, b, radius, simultaneous, can_link):
    return (a.camera_id != b.camera_id and hypot(a.x - b.x, a.y - b.y) <= radius
            and (can_link is None or can_link(a, b, simultaneous)))


class CameraTrackAssociator:
    """Maintain short-lived aliases for venue IDs within one server process."""

    def __init__(self):
        self._aliases = {}
        self._next_id = 1

    def _allocate(self):
        venue_id = f"venue_{self._next_id}"
        self._next_id += 1
        return venue_id

    @staticmethod
    def _group_matches(sample, aliases, visible, can_link):
        if any(alias.camera_id == sample.camera_id for alias in aliases):
            return False
        simultaneous = [anchor for anchor in visible if abs(anchor.stamp - sample.stamp) <= SYNC_WINDOW_SEC]
        if simultaneous:
            return all(_within(anchor, sample, SYNC_RADIUS_M, True, can_link) for anchor in simultaneous)

        anchor = max(aliases, key=lambda alias: (alias.stamp, alias.key))
        elapsed = sample.stamp - anchor.stamp
        if not 0 < elapsed <= HANDOFF_WINDOW_SEC:
            return False
        distance = min(HANDOFF_MAX_DISTANCE_M, HANDOFF_POSITION_TOLERANCE_M + HANDOFF_MAX_SPEED_M_S * elapsed)
        return _within(anchor, sample, distance, False, can_link)

    def associate(self, samples, now, *, can_link=None):
        """Return a venue ID for each supplied local key without refreshing repeated frames."""
        current = {sample.key: sample for sample in samples}
        active_aliases = defaultdict(list)
        for key, alias in tuple(self._aliases.items()):
            incoming = current.get(key)
            if now - alias.sample.stamp > TRACK_TTL_SEC and (incoming is None or incoming.stamp > alias.sample.stamp):
                del self._aliases[key]
                continue
            if incoming is None:
                continue
            sample = incoming if incoming.stamp > alias.sample.stamp else alias.sample
            venue_id = alias.venue_id
            if now - sample.stamp <= TRACK_TTL_SEC:
                # Keep the earlier established alias when current views show a clear conflict.
                if any(abs(a.stamp - sample.stamp) <= SYNC_WINDOW_SEC
                       and hypot(a.x - sample.x, a.y - sample.y) > SYNC_CONFLICT_RADIUS_M
                       for a in active_aliases[venue_id]):
                    venue_id = self._allocate()
                active_aliases[venue_id].append(sample)
            self._aliases[key] = _Alias(sample, venue_id)

        unknown = {key: current[key] for key in sorted(current.keys() - self._aliases.keys())}
        if not unknown:
            return {key: self._aliases[key].venue_id for key in current}

        groups, visible, group_index = defaultdict(list), defaultdict(list), defaultdict(set)
        for key, alias in self._aliases.items():
            sample, venue_id = alias.sample, alias.venue_id
            if now - sample.stamp > TRACK_TTL_SEC:
                continue
            groups[venue_id].append(sample)
            group_index[_bucket(sample)].add(venue_id)
            if key in current:
                visible[venue_id].append(sample)

        graph = defaultdict(set)
        sample_index = defaultdict(list)
        for key, sample in unknown.items():
            if now - sample.stamp > TRACK_TTL_SEC:
                continue
            node = ("sample", key)
            for neighbor in _nearby(sample_index, sample):
                old, new = (neighbor, sample) if neighbor.stamp <= sample.stamp else (sample, neighbor)
                if new.stamp - old.stamp <= SYNC_WINDOW_SEC and _within(old, new, SYNC_RADIUS_M, True, can_link):
                    peer = ("sample", neighbor.key)
                    graph[node].add(peer)
                    graph[peer].add(node)
            sample_index[_bucket(sample)].append(sample)

            for venue_id in set(_nearby(group_index, sample)):
                if self._group_matches(sample, groups[venue_id], visible[venue_id], can_link):
                    peer = ("venue", venue_id)
                    graph[node].add(peer)
                    graph[peer].add(node)

        processed = set()
        for key in unknown:
            node = ("sample", key)
            if node in processed:
                continue
            component = set()
            pending = [node]
            while pending:
                candidate = pending.pop()
                if candidate not in component:
                    component.add(candidate)
                    pending.extend(graph[candidate] - component)
            processed.update(component)
            self._assign_component(component, unknown, graph)

        return {key: self._aliases[key].venue_id for key in current}

    def _assign_component(self, component, unknown, graph):
        keys = sorted(key for kind, key in component if kind == "sample")
        venues = [key for kind, key in component if kind == "venue"]
        cameras = {unknown[key].camera_id for key in keys}
        # A complete, one-camera-per-sample group may agree on one existing ID.
        # Ambiguous components and competing existing IDs are kept separate.
        can_share = (len(venues) <= 1 and len(cameras) == len(keys)
                     and all(len(graph[node]) == len(component) - 1 for node in component))
        shared = (venues[0] if venues else self._allocate()) if can_share else None
        for key in keys:
            self._aliases[key] = _Alias(unknown[key], shared if shared is not None else self._allocate())
