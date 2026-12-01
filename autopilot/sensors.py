"""The car's sensors: a LiDAR that measures distances, and the lane measurements a camera
can make.

LiDAR fires a fan of laser rays and times how long each takes to bounce back, so it knows
how far away things are in every direction. It measures shapes, not colours: it sees
other cars, kerbs, guardrails and the highway's centre barrier, but not painted lines,
and it works the same in daylight, at night and in any colour scheme. Fog scatters the
beams, so in fog it sees less far; rain adds noise.

The camera is the opposite: it sees paint and colour (lane lines, the centre line, how the
road bends far ahead), but judging exact distances from a flat picture is hard. Its job
here is to estimate a few lane measurements; lane_truth gives the true values, which are
the labels the camera network learns from.
"""
import math
from dataclasses import dataclass

import numpy as np

from .world import CAR_LEN, CAR_W, DS, RAIL_LAT, ROAD_HALF, SHOULDER, bend

N_RAYS = 32
LIDAR_RANGE = 60.0                                   # metres
RAY_ANGLES = np.radians(np.linspace(-80, 80, N_RAYS))   # left to right, relative to the car
_STEPS = np.arange(0.5, LIDAR_RANGE + 0.01, 0.5)     # sample points along each ray (m)
FOG_RANGE = {0: LIDAR_RANGE, 1: 40.0, 2: 22.0}       # fog scatters the beams

# What a ray hit (for drawing; the network only gets the distances)
NOTHING, EDGE, BARRIER, CAR, ONCOMING = 0, 1, 2, 3, 4

# The solid edge on your left (a kerb, or a guardrail beyond a shoulder or verge)
LEFT_EDGE = {"city": ROAD_HALF, "night": ROAD_HALF, "suburbs": ROAD_HALF,
             "highway": ROAD_HALF + SHOULDER + 0.4, "countryside": RAIL_LAT}
RIGHT_EDGE = {"city": ROAD_HALF, "night": ROAD_HALF, "suburbs": ROAD_HALF,
              "highway": 0.3, "countryside": RAIL_LAT}          # the highway has a centre barrier

# The lane measurements a camera can make, and how they are scaled for the networks
LANE_NAMES = ("position", "heading", "bend 12 m", "bend 25 m", "bend 45 m")
LANE_SCALE = np.array([3.2, 0.25, 2.0, 6.0, 16.0], np.float32)
_BEND_AT = (12.0, 25.0, 45.0)


@dataclass
class SensorFaults:
    """Things that can go wrong with the sensors (Break mode)."""
    lidar_off: bool = False      # no returns at all
    lidar_noise: bool = False    # jittery distances and missing returns
    camera_off: bool = False     # no lane measurements


def lidar(track, car, traffic, weather=None, faults=None, rng=None):
    """Cast the rays. Returns (distances in metres, what each ray hit)."""
    dist = np.full(N_RAYS, LIDAR_RANGE, np.float32)
    kind = np.zeros(N_RAYS, np.int8)
    if faults is not None and faults.lidar_off:
        return dist, kind
    angle = car.psi + RAY_ANGLES[:, None]                            # (rays, 1)
    fwd = _STEPS[None, :] * np.cos(angle)                            # along the road
    lat = car.x + _STEPS[None, :] * np.sin(angle)                    # across the road
    road = bend(track, car.s, int(LIDAR_RANGE / DS) + 2)
    ahead = np.clip(fwd, 0, LIDAR_RANGE)
    k = ahead / DS
    i = np.minimum(k.astype(int), len(road) - 2)
    lat_rel = lat - (road[i] + (road[i + 1] - road[i]) * (k - i))    # sideways from the road centre

    left, right = LEFT_EDGE[track.env], RIGHT_EDGE[track.env]
    hit_kind = np.zeros(lat.shape, np.int8)
    hit_kind[lat_rel < -left] = EDGE
    hit_kind[lat_rel > right] = BARRIER if track.env == "highway" else EDGE
    if traffic is not None:
        gaps = traffic.gaps(car.s)
        near = np.nonzero((gaps > -10) & (gaps < LIDAR_RANGE + 5))[0]
        for j in near:
            inside = (np.abs(fwd - gaps[j]) < CAR_LEN / 2) & (np.abs(lat_rel - traffic.x[j]) < CAR_W / 2)
            hit_kind[inside & (hit_kind == 0)] = ONCOMING if traffic.oncoming[j] else CAR
    hits = hit_kind > 0
    first = np.where(hits.any(axis=1), hits.argmax(axis=1), -1)
    for r in np.nonzero(first >= 0)[0]:
        dist[r] = _STEPS[first[r]]
        kind[r] = hit_kind[r, first[r]]

    if weather is not None:
        reach = FOG_RANGE[weather.fog]
        lost = dist > reach
        dist[lost], kind[lost] = LIDAR_RANGE, NOTHING
    noisy = (weather is not None and weather.rain) or (faults is not None and faults.lidar_noise)
    if noisy:
        rng = rng or np.random.default_rng()
        sigma = 1.5 if faults is not None and faults.lidar_noise else 0.4
        dist = np.clip(dist + rng.normal(0, sigma, N_RAYS), 0.5, LIDAR_RANGE).astype(np.float32)
        drop = rng.random(N_RAYS) < (0.25 if faults is not None and faults.lidar_noise else 0.04)
        dist[drop], kind[drop] = LIDAR_RANGE, NOTHING
    return dist, kind


def lane_truth(track, car):
    """The true lane measurements: where the car is across the road (from the centre
    line), its heading, and how far the road bends at 12, 25 and 45 m ahead."""
    road = bend(track, car.s, int(50 / DS) + 2)
    bends = [road[int(d / DS)] for d in _BEND_AT]
    return np.array([car.x, car.psi, *bends], np.float32) / LANE_SCALE


def ray_points(track, car, dist):
    """End points of the rays for drawing: distance ahead along the road, and sideways
    position measured from the road centre there (the renderer's coordinates)."""
    angle = car.psi + RAY_ANGLES
    fwd = dist * np.cos(angle)
    lat = car.x + dist * np.sin(angle)
    road = bend(track, car.s, int(LIDAR_RANGE / DS) + 2)
    k = np.clip(fwd, 0, LIDAR_RANGE) / DS
    i = np.minimum(k.astype(int), len(road) - 2)
    return fwd, lat - (road[i] + (road[i + 1] - road[i]) * (k - i))


def angle_of(ray):
    return math.degrees(RAY_ANGLES[ray])
