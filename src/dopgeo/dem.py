"""数字高程模型（DEM）：查询任意经纬度的地面海拔。

为什么需要：ADS-B 报告的是飞机的"海拔高度"，不是"离地高度"。
要算飞机到听者的直线距离（斜距），必须知道听者所在地面的海拔。
例：飞机海拔 1000 米，听者在海拔 400 米的山上，那飞机离地其实只有 600 米。

数据源：AWS 公开的 Terrain Tiles（Terrarium 格式），免费、无需注册。
  https://registry.opendata.aws/terrain-tiles/
每个瓦片是 256×256 的 PNG，颜色编码海拔：
  海拔(米) = R × 256 + G + B / 256 − 32768
缩放级别 zoom=10 时每像素约 120 米（北纬 40 度），对本方法足够。
"""

from __future__ import annotations

import os
import sys
import time
import urllib.request

import numpy as np

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


class DEM:
    def __init__(self, cache_dir: str = "data/dem_cache", zoom: int = 10,
                 clip_sea_level: bool = True, fallback_m: float | None = 0.0):
        """
        clip_sea_level : Terrarium 数据包含海底地形（水面以下是负数），
                         听者不可能在海底，所以把负值截成 0（水面）。
        fallback_m     : 重试多次仍下载失败时使用的固定海拔（默认 0 = 海平面，会打印警告）；
                         None 表示失败就报错。
        """
        self.cache_dir = cache_dir
        self.zoom = zoom
        self.clip = clip_sea_level
        self.fallback = fallback_m
        self._tiles: dict[tuple[int, int], np.ndarray | None] = {}
        os.makedirs(cache_dir, exist_ok=True)

    def _tile(self, x: int, y: int) -> np.ndarray | None:
        key = (x, y)
        if key in self._tiles:
            return self._tiles[key]
        path = os.path.join(self.cache_dir, f"{self.zoom}_{x}_{y}.png")
        arr = None
        last_err = None
        for attempt in range(5):  # 网络偶尔抖动，重试几次
            try:
                if not os.path.exists(path):
                    url = TILE_URL.format(z=self.zoom, x=x, y=y)
                    with urllib.request.urlopen(url, timeout=30) as r:
                        data = r.read()
                    tmp = f"{path}.{os.getpid()}.tmp"  # 先写临时文件再改名，多进程同时下载也不会读到半个文件
                    with open(tmp, "wb") as f:
                        f.write(data)
                    os.replace(tmp, path)
                from PIL import Image

                im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
                arr = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                if os.path.exists(path):  # 缓存文件可能是坏的，删掉重下
                    os.remove(path)
                time.sleep(1.5 * (attempt + 1))
        if arr is None:
            if self.fallback is None:
                raise RuntimeError(f"DEM 瓦片 {self.zoom}/{x}/{y} 下载失败：{last_err}")
            print(f"\n[警告] DEM 瓦片 {self.zoom}/{x}/{y} 下载失败，用 {self.fallback} 米代替", file=sys.stderr)
        self._tiles[key] = arr
        return arr

    def elevation(self, lat, lon) -> np.ndarray:
        """双线性插值查询海拔（米）。lat/lon 可以是数组。"""
        lat = np.atleast_1d(np.asarray(lat, float))
        lon = np.atleast_1d(np.asarray(lon, float))
        n = 2 ** self.zoom
        fx = (lon + 180.0) / 360.0 * n
        lr = np.radians(lat)
        fy = (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / np.pi) / 2 * n
        px = fx * 256 - 0.5
        py = fy * 256 - 0.5
        out = np.empty(lat.shape)
        tx_all = np.floor(fx).astype(int)
        ty_all = np.floor(fy).astype(int)
        for tx, ty in set(zip(tx_all.tolist(), ty_all.tolist())):
            m = (tx_all == tx) & (ty_all == ty)
            arr = self._tile(tx, ty)
            if arr is None:
                out[m] = self.fallback
                continue
            lx = np.clip(px[m] - tx * 256, 0, 255)
            ly = np.clip(py[m] - ty * 256, 0, 255)
            x0 = np.clip(np.floor(lx).astype(int), 0, 254)
            y0 = np.clip(np.floor(ly).astype(int), 0, 254)
            ax, ay = lx - x0, ly - y0
            v = (arr[y0, x0] * (1 - ax) * (1 - ay) + arr[y0, x0 + 1] * ax * (1 - ay)
                 + arr[y0 + 1, x0] * (1 - ax) * ay + arr[y0 + 1, x0 + 1] * ax * ay)
            out[m] = v
        if self.clip:
            out = np.maximum(out, 0.0)
        return out


class FlatDEM:
    """不联网时的替代品：假设所有地方都是同一个海拔。"""

    def __init__(self, elevation_m: float = 0.0):
        self.h = elevation_m

    def elevation(self, lat, lon) -> np.ndarray:
        return np.full(np.atleast_1d(np.asarray(lat)).shape, self.h, dtype=float)
