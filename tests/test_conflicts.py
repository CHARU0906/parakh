import numpy as np

from parakh.conflicts import MAX_BLOCKED, blocked_view, encounters, near_misses
from parakh.track import Tracker


def path(id, kind, t0, t1, start, end, w, h):
    t = np.arange(t0, t1, 0.1)
    k = (t - t0)[:, None] / (t1 - t0)
    c = np.array(start) * (1 - k) + np.array(end) * k           # bottom centre of the box
    return dict(id=id, kind=kind, t=t, boxes=np.c_[c[:, 0] - w / 2, c[:, 1] - h, c[:, 0] + w / 2, c[:, 1]])


def crossing(gap):
    """A person walks up x=500 and clears the car's path (y=280) at t=6. The car arrives `gap` seconds later."""
    person = path(1, "pedestrian", 0, 10, (500, 400), (500, 200), 20, 60)
    car = path(2, "vehicle", 0, 10, (460 - 100 * (6 + gap), 310), (460 + 100 * (4 - gap), 310), 100, 60)
    return [person, car]


def test_time_gap_is_measured():
    e = encounters(crossing(1.0))
    assert len(e) == 1 and abs(e[0]["pet"] - 1.0) < 0.35 and e[0]["first"] == "pedestrian"
    assert len(near_misses(e)) == 1


def test_wide_gap_is_not_a_near_miss():
    assert near_misses(encounters(crossing(3.0))) == []


def test_parked_car_is_ignored():
    person = path(1, "pedestrian", 0, 10, (500, 400), (500, 200), 20, 60)
    assert encounters([person, path(2, "vehicle", 0, 10, (500, 310), (501, 310), 100, 60)]) == []


def test_fast_person_is_a_rider():
    for speed, kind in ((50, "pedestrian"), (250, "two-wheeler")):
        tr = Tracker()
        for i in range(60):
            x = i * 0.04 * speed
            tr.update(i * 0.04, np.array([[x, 100, x + 30, 160, 0.9, 0]]))
        assert [t["kind"] for t in tr.result()] == [kind]


def test_blocked_camera_is_refused():
    person = path(1, "pedestrian", 0, 10, (500, 300), (520, 300), 20, 60)
    bus = path(2, "vehicle", 0, 10, (480, 320), (540, 320), 200, 120)
    far = path(3, "vehicle", 0, 10, (1480, 320), (1540, 320), 200, 120)
    assert blocked_view([person, bus]) > MAX_BLOCKED and blocked_view([person, far]) == 0
