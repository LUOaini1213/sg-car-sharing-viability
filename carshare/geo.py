"""Small dependency-free geometry helpers: point-in-polygon, area, SVY21 to WGS84."""
from __future__ import annotations

import math

# SVY21 projection parameters (Singapore Land Authority): Transverse Mercator on WGS84.
_A = 6378137.0
_F = 1 / 298.257223563
_LAT0 = math.radians(1.366666)
_LON0 = math.radians(103.833333)
_N0 = 38744.572
_E0 = 28001.642


def _meridian_arc(lat: float) -> float:
    e2 = 2 * _F - _F * _F
    e4, e6 = e2 * e2, e2 ** 3
    return _A * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * lat
                 - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * math.sin(2 * lat)
                 + (15 * e4 / 256 + 45 * e6 / 1024) * math.sin(4 * lat)
                 - (35 * e6 / 3072) * math.sin(6 * lat))


def svy21_to_wgs84(northing: float, easting: float) -> tuple[float, float]:
    """Return (lat, lon) in degrees for SVY21 northing/easting in metres.

    Second-order inverse Transverse Mercator; Singapore spans under 30 km from the
    projection origin, where the omitted higher-order terms are below a metre.
    """
    e2 = 2 * _F - _F * _F
    m = _meridian_arc(_LAT0) + (northing - _N0)
    lat1 = m / _A
    for _ in range(8):  # footpoint latitude
        lat1 += (m - _meridian_arc(lat1)) / _A
    sin1, cos1, tan1 = math.sin(lat1), math.cos(lat1), math.tan(lat1)
    nu = _A / math.sqrt(1 - e2 * sin1 * sin1)
    rho = _A * (1 - e2) / (1 - e2 * sin1 * sin1) ** 1.5
    de = easting - _E0
    lat = lat1 - tan1 * de * de / (2 * rho * nu)
    lon = _LON0 + de / (nu * cos1)
    return math.degrees(lat), math.degrees(lon)


def point_in_ring(x: float, y: float, ring: list) -> bool:
    """Ray casting; ring is a list of [x, y] (closed or open)."""
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def _polygons(geometry: dict) -> list:
    if geometry["type"] == "Polygon":
        return [geometry["coordinates"]]
    if geometry["type"] == "MultiPolygon":
        return geometry["coordinates"]
    raise ValueError(f"unsupported geometry {geometry['type']}")


def point_in_geometry(lon: float, lat: float, geometry: dict) -> bool:
    """True if the point is inside an outer ring and not inside one of its holes."""
    for rings in _polygons(geometry):
        if point_in_ring(lon, lat, rings[0]) and not any(point_in_ring(lon, lat, h) for h in rings[1:]):
            return True
    return False


def _ring_area_km2(ring: list) -> float:
    lat0 = math.radians(sum(p[1] for p in ring) / len(ring))
    kx, ky = 111.320 * math.cos(lat0), 110.574
    s = 0.0
    for i in range(len(ring)):
        x1, y1 = ring[i][0] * kx, ring[i][1] * ky
        x2, y2 = ring[(i + 1) % len(ring)][0] * kx, ring[(i + 1) % len(ring)][1] * ky
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def geometry_area_km2(geometry: dict) -> float:
    """Planar area (local equirectangular approximation), holes subtracted."""
    total = 0.0
    for rings in _polygons(geometry):
        total += _ring_area_km2(rings[0]) - sum(_ring_area_km2(h) for h in rings[1:])
    return total
