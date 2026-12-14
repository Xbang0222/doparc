"""音频处理：读取录音、计算频谱图、从频谱图里"描出"多普勒曲线。

频谱图（spectrogram）= 把声音按时间切成小段，每段做傅里叶变换，
横轴是时间、纵轴是频率、亮度是该频率在该时刻有多响。
飞机螺旋桨发出的是"单一音调 + 谐波"，在频谱图上是一条条细线；
飞机飞过时这些线会按多普勒效应先高后低地弯下来。
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np
from scipy.signal import stft


def load_audio(path: str, sr: int = 8000, start: float | None = None,
               duration: float | None = None) -> tuple[np.ndarray, int]:
    """用 ffmpeg 读取任意格式音频（mp3/m4a/webm/wav/mp4…），转成单声道 float32。

    默认重采样到 8 kHz：螺旋桨飞机的基频和前几个谐波都在 50–1000 Hz，8 kHz 足够，
    还能让 1 小时录音的计算量降下来。
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", path]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy(), sr


@dataclass
class Spectrogram:
    t: np.ndarray       # (T,) 帧中心时刻（秒，录音时间轴）
    f: np.ndarray       # (F,) 频率（Hz）
    db: np.ndarray      # (F, T) 归一化后的亮度（dB，已减去每个频率的中位数背景）

    @property
    def dt(self) -> float:
        return float(self.t[1] - self.t[0]) if len(self.t) > 1 else 1.0

    @property
    def df(self) -> float:
        return float(self.f[1] - self.f[0]) if len(self.f) > 1 else 1.0

    def crop(self, t0, t1, f0, f1) -> Spectrogram:
        mt = (self.t >= t0) & (self.t <= t1)
        mf = (self.f >= f0) & (self.f <= f1)
        return Spectrogram(self.t[mt], self.f[mf], self.db[np.ix_(mf, mt)])

    def save(self, path: str) -> None:
        np.savez_compressed(path, t=self.t, f=self.f, db=self.db.astype(np.float32))

    @staticmethod
    def load(path: str) -> Spectrogram:
        z = np.load(path)
        return Spectrogram(z["t"], z["f"], z["db"])


def compute_spectrogram(x: np.ndarray, sr: int, win_s: float = 1.0, hop_s: float = 0.125,
                        fmin: float = 20.0, fmax: float = 1000.0, t_offset: float = 0.0,
                        whiten: bool = True) -> Spectrogram:
    """计算频谱图。

    win_s : 窗口长度。越长频率越精细（分辨率≈1/win_s Hz），但时间越模糊。
            多普勒曲线变化较慢，1 秒窗口（1 Hz 分辨率）+ 补零插值是不错的折中。
    hop_s : 帧间隔。
    whiten: 每个频率减去自己的中位数，把持续存在的背景噪声压平，让弯曲的细线更显眼。
            这一步就是视频里"放大到正确频段、提高分辨率之后才看得见"的那个效果。
    """
    nper = int(round(win_s * sr))
    hop = max(1, int(round(hop_s * sr)))
    nfft = 1 << int(np.ceil(np.log2(nper * 2)))  # 补零一倍，频率轴更平滑
    # 分块计算：一小时录音一次性做 STFT 要 4 GB 内存（16384 点 FFT × 28800 帧 × 复数），
    # 每次只算 1000 帧、只保留需要的频段，内存降到 ~150 MB
    n_frames = max(0, (len(x) - nper) // hop + 1)
    blocks_p, blocks_t = [], []
    f = m = None
    for j0 in range(0, n_frames, 1000):
        j1 = min(n_frames, j0 + 1000)
        seg = x[j0 * hop:(j1 - 1) * hop + nper]
        f, t, Z = stft(seg, fs=sr, window="hann", nperseg=nper, noverlap=nper - hop, nfft=nfft,
                       boundary=None, padded=False)
        m = (f >= fmin) & (f <= fmax)
        blocks_p.append(10 * np.log10(np.abs(Z[m]) ** 2 + 1e-14))
        blocks_t.append(t + j0 * hop / sr)
        del Z
    if f is None:
        raise ValueError("音频太短，不够一个 FFT 窗口")
    p = np.concatenate(blocks_p, axis=1)
    t = np.concatenate(blocks_t)
    if whiten:
        p = p - np.median(p, axis=1, keepdims=True)
    return Spectrogram(t + t_offset, f[m], p.astype(np.float32))


def extract_ridge(spec: Spectrogram, t0: float, t1: float, f_lo: float, f_hi: float,
                  max_slope_hz_s: float = 4.0, smooth_penalty: float = 0.5,
                  min_db: float = 3.0, anchors: list[tuple[float, float]] | None = None,
                  anchor_tol_hz: float = 6.0):
    """在给定的时间-频率框里，自动"描出"一条最亮、最连贯的曲线（动态规划/维特比算法）。

    想象从左到右一帧一帧走，每一帧选一个频率格子，目标是：
      经过的格子尽量亮  +  相邻两帧之间频率不要乱跳（多普勒曲线是平滑的）
    动态规划能在所有可能路径里找到总分最高的那条。

    max_slope_hz_s : 曲线最大斜率（Hz/秒），限制每帧最多跳几个格子
    smooth_penalty : 频率跳动的惩罚系数
    min_db         : 亮度低于这个值的点视为"没看到曲线"，不输出（但路径仍会穿过）
    anchors        : 可选的手动锚点 [(t, f), ...]，强制曲线经过这些点附近
                     （框里有多条线时用来指定"我要的是这一条"）

    返回 (t, f, db) 三个数组：曲线上每一帧的时间、频率、亮度。
    """
    sub = spec.crop(t0, t1, f_lo, f_hi)
    P = np.clip(sub.db, 0, None).astype(np.float64)
    F, T = P.shape
    if F < 3 or not T:
        raise ValueError("描线范围至少需要 3 个频率格和 1 个时间帧")
    if anchors:
        for ta, fa in anchors:
            j = int(np.argmin(np.abs(sub.t - ta)))
            mask = np.abs(sub.f - fa) > anchor_tol_hz
            P[mask, j] -= 1e3
    max_step = max(1, int(np.ceil(max_slope_hz_s * sub.dt / sub.df)))
    # 位移只取决于频率网格，预先算好源、目标切片。保留从负到正的遍历及并列规则。
    max_step = min(max_step, F - 1)
    transitions = [(slice(max(0, -s), min(F, F - s)), slice(max(0, s), min(F, F + s)),
                    smooth_penalty * abs(s)) for s in range(-max_step, max_step + 1)]

    score = P[:, 0].copy()
    back = np.zeros((F, T), dtype=np.int32)
    idx = np.arange(F, dtype=np.int32)
    for j in range(1, T):
        best = np.full(F, -np.inf)
        arg = back[:, j]
        for src, dst, pn in transitions:
            cand = score[src] - pn
            better = cand > best[dst]
            np.copyto(best[dst], cand, where=better)
            np.copyto(arg[dst], idx[src], where=better)
        score = best + P[:, j]
    path = np.zeros(T, dtype=np.int64)
    path[-1] = int(np.argmax(score))
    for j in range(T - 1, 0, -1):
        path[j - 1] = back[path[j], j]

    # 抛物线插值，把频率细化到格子之间
    fi = path.astype(float)
    k = np.clip(path, 1, F - 2)
    a, b, c = sub.db[k - 1, np.arange(T)], sub.db[k, np.arange(T)], sub.db[k + 1, np.arange(T)]
    den = a - 2 * b + c
    off = np.divide(0.5 * (a - c), den, out=np.zeros_like(den), where=np.abs(den) > 1e-9)
    fi = k + np.clip(off, -0.5, 0.5)
    freq = sub.f[0] + fi * sub.df
    db = sub.db[path, np.arange(T)]
    keep = db >= min_db
    return sub.t[keep], freq[keep], db[keep]
