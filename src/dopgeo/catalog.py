"""Names and bounds shared by entry points without importing numerical or UI libraries."""

# 美国本土（不含阿拉斯加、夏威夷）的大致范围
CONUS_BBOX = (24.0, 50.0, -125.5, -66.0)  # (lat_min, lat_max, lon_min, lon_max)

# extract --region 的预设范围。adsb.lol 的数据是全球的，方法本身也不依赖国家；
# 覆盖率（地面接收站密度）各地差别很大，美国和欧洲最好。其他地方用 --bbox 自己指定。
REGIONS: dict[str, tuple[float, float, float, float]] = {
    "conus": CONUS_BBOX,
    "alaska": (51.0, 72.0, -170.0, -129.0),
    "hawaii": (18.5, 22.5, -160.5, -154.5),
    "canada": (41.5, 60.0, -141.0, -52.0),
    "europe": (34.0, 72.0, -25.0, 45.0),
    "japan": (24.0, 46.0, 122.0, 146.0),
    "australia": (-44.0, -10.0, 112.0, 154.0),
    "world": (-90.0, 90.0, -180.0, 180.0),
}

ANALYSIS_PROFILES = ("v1", "fine", "carrier-fine")
LOCAL_PROFILES = ("v1", "carrier-path")
PROFILES = tuple(dict.fromkeys((*ANALYSIS_PROFILES, *LOCAL_PROFILES)))
CHECKS = ("media", "web", "gpu", "native")
