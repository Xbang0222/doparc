"""地理坐标工具：经纬度 <-> 本地平面坐标（米）、全局网格吸附。

本项目的所有物理计算都在一个"本地平面坐标系"（ENU：东-北-天）里做：
以某个参考点为原点，x 向东、y 向北、z 向上，单位米。
搜索范围通常只有几十公里，用等距圆柱投影近似误差 < 0.1%，足够用。
"""

from __future__ import annotations

import numpy as np

EARTH_R = 6_371_008.8  # 地球平均半径（米）
FT = 0.3048            # 1 英尺 = 0.3048 米
KT = 0.514444          # 1 节 = 0.514444 米/秒
FPM = FT / 60.0        # 1 英尺/分钟 = 0.00508 米/秒


def to_local(lat, lon, lat0: float, lon0: float):
    """经纬度 -> 以 (lat0, lon0) 为原点的本地平面坐标 (x 东, y 北)，单位米。"""
    k = np.pi / 180.0 * EARTH_R
    x = (np.asarray(lon) - lon0) * k * np.cos(np.radians(lat0))
    y = (np.asarray(lat) - lat0) * k
    return x, y


def from_local(x, y, lat0: float, lon0: float):
    """本地平面坐标 -> 经纬度。"""
    k = np.pi / 180.0 * EARTH_R
    lat = lat0 + np.asarray(y) / k
    lon = lon0 + np.asarray(x) / (k * np.cos(np.radians(lat0)))
    return lat, lon


def haversine_m(lat1, lon1, lat2, lon2):
    """两点间大圆距离（米）。"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def snap_to_grid(lat, lon, spacing_m: float):
    """把点吸附到一个全球统一的网格上，返回 (行号, 列号, 网格中心纬度, 网格中心经度)。

    纬度方向固定步长；经度步长按"该行中心纬度"计算，保证同一行内间距约等于 spacing_m。
    这样不同航班生成的候选点只要落在同一格，就会被合并成同一个候选点（去重）。
    """
    dlat = spacing_m / (np.pi / 180.0 * EARTH_R)
    row = np.round(np.asarray(lat) / dlat).astype(np.int64)
    lat_c = row * dlat
    dlon = dlat / np.cos(np.radians(lat_c))
    col = np.round(np.asarray(lon) / dlon).astype(np.int64)
    lon_c = col * dlon
    return row, col, lat_c, lon_c
