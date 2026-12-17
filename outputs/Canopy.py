# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2", "scipy>=1.14", "soundfile>=0.13", "pillow>=11"]
# ///
"""Canopy. Run with uv run Canopy.py. All sound originates in spectral drawings.
Save this script in a new folder for each revision you want to keep.
It writes Canopy.wav, Canopy.png and Canopy.html beside itself on every run.
The original recording is not needed. The player uses MP3 if ffmpeg is available
and lossless FLAC otherwise.

BPM changes the beat grid for the whole piece. A beat is a quarter note.
SEED changes the small details of weather and movement.
CALLS gives time offsets and pitch curves in seconds and Hz.
VOICE gives start beat, MIDI note (60 is middle C), length in beats and intensity.
GUITAR holds the voicings. CHANGES gives the start beat of each chord.
The song begins at beat zero in its own score. Part III reuses that score.

Paper.stroke and Paper.mist draw the complex spectrogram. Paper.read plays it.
For the listening test, compare travel, align and ears. The spectrum function
makes a picture of the result at a higher pitch resolution than the small brushes.
"""

import base64
import io
import json
import shutil
import subprocess
import tempfile
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont
from scipy import fft, signal
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

# Edit here, then render. Acoustic details such as leaf impacts stay in seconds.
BPM = 108
SEED = 8319
TRANSPOSE = 0
MOTION = 1.0  # 0 for an untouched forest, 1 for full movement
LEAD, STRINGS, DRIZZLE = 1.0, 1.0, 1.0
OUT = Path(__file__).resolve().parent
SR = 48000
B = 60 / BPM
SONG, WOODS, END = 44, 100, 184
TAU = 2 * np.pi


def samples(s):
    return round(s * SR)


def hz(n):
    return 440 * 2 ** ((np.asarray(n) + TRANSPOSE - 69) / 12)


def unit(x):
    return np.clip(x, 0, 1)


def ease(x):
    v = unit(x)
    return v * v * (3 - 2 * v)


def rms(x):
    return np.sqrt(np.mean(x * x) + 1e-18)


def line(t, knots):
    return np.interp(t, *zip(*knots))


def ramp(t, l, r, a, b):
    return ease((t - l) / a) * ease((r - t) / b)


def aircut(x, f, kind="highpass", n=2):
    return signal.sosfilt(signal.butter(n, f, kind, fs=SR, output="sos"), x, axis=0).astype("f")


def randomize(k):
    global rng, rand
    rng = np.random.default_rng(SEED + k)
    rand = rng.uniform


# Each row is one column of the spectrogram. Curves have continuously integrated
# phase. The short Hann spectrum is the antialiased brush for a fractional bin.
# Wide brushes instead paint independent random phases under a moving mask.
class Paper:
    def __init__(self, seconds, n=2048):
        self.n = n
        self.h = n // 8
        self.length = samples(seconds)
        self.t = np.arange(int(np.ceil(self.length / self.h)) + 1) * self.h / SR
        self.F = np.arange(n // 2 + 1) * SR / n
        self.z = np.zeros((len(self.t), len(self.F)), np.complex64)

    def stroke(self, freq, level, phase=None):
        f = np.broadcast_to(freq, self.t.shape)
        ph = np.cumsum(f) * (TAU * self.h / SR) - f * (np.pi * self.h / SR)
        ph += rand(0, TAU) if phase is None else phase
        k = f * self.n / SR
        i = np.rint(k).astype(int)[:, None] + np.arange(-5, 6)
        u = k[:, None] - i
        shape = 0.5 * np.sinc(u) + 0.25 * (np.sinc(u - 1) + np.sinc(u + 1))
        s = level * np.exp(1j * ph) * (0.5 * self.n)
        ok = (i > 0) & (i < self.n // 2)
        self.z[np.arange(len(f))[:, None], i.clip(0, self.n // 2)] += shape * s[:, None] * ok

    def mist(self, f, w, amp, lo=0, hi=17000):
        i = slice(max(1, int(lo * self.n / SR)), min(self.n // 2, int(hi * self.n / SR) + 1))
        d = (self.F[i][None, :] - np.asarray(f).reshape(-1, 1)) / np.asarray(w).reshape(-1, 1)
        mask = np.exp(-0.5 * d**2)
        mask /= np.sqrt(np.sum(mask**2, axis=1, keepdims=True) + 1e-12)
        shape = (len(self.t), mask.shape[1])
        noise = rng.standard_normal(shape, dtype="f") + 1j * rng.standard_normal(shape, dtype="f")
        self.z[:, i] += noise * (mask * (self.n * 0.71) * np.asarray(amp).reshape(-1, 1))

    def read(self):
        # Overlap add a centered inverse transform. Four overlapping Hann
        # pairs at any sample give a squared window sum of 3.
        n, h = self.n, self.h
        tmp = fft.irfft(self.z, axis=1)
        tmp = np.roll(tmp, n // 2, axis=1) * signal.windows.hann(n, sym=False).astype("f") / 3
        y = np.zeros(len(tmp) * h + n, "f")
        for j in range(n // h):
            a = tmp[j :: n // h].reshape(-1)
            y[j * h : j * h + len(a)] += a
        y = y[n // 2 : n // 2 + self.length]
        k = min(120, len(y) // 3)
        y[:k] *= np.linspace(0, 1, k)
        y[-k:] *= np.linspace(1, 0, k)
        return y


def blank(beats):
    return np.zeros((samples(beats * B), 2), "f")


def place(dst, beat, x, vol=1.0, pan=0.0):
    i = samples(beat * B)
    if i < 0:
        x = x[-i:]
        i = 0
    n = min(len(x), len(dst) - i)
    if n <= 0:
        return
    if x.ndim == 2:
        dst[i : i + n] += x[:n] * vol
    else:
        for c, sign in [(0, -1), (1, 1)]:
            a = i + round(max(0, -sign * pan) * 0.00047 * SR)
            m = min(n, len(dst) - a)
            if m > 0:
                dst[a : a + m, c] += x[:m] * (vol * np.sqrt(1 + sign * pan))


def room(x, wet=0.24, size=1.8):
    # Distant canopy reflections, a different impulse for each ear.
    out = x.copy()
    for c in range(2):
        t = np.arange(samples(size)) / SR
        ir = rng.normal(size=len(t)) * np.exp(-7 * t / size) * ease((t - 0.022) / 0.05)
        ir = aircut(aircut(ir, 4800, "lowpass"), 230)
        ir /= np.linalg.norm(ir)
        for d, v in [(0.038, 0.33), (0.079, 0.24), (0.122, 0.18), (0.193, 0.12)]:
            ir[samples(d * rand(0.94, 1.06))] += v
        out[:, c] += wet * signal.oaconvolve(ir, 0.74 * x[:, c] + 0.26 * x[:, 1 - c])[: len(x)]
    return out


# Small natural gestures. Each entry is a path through time and frequency.
CALLS = [
    [
        (0, 0.142, [1650, 1920, 2220, 2280, 2100, 1460], 0.92),
        (0.173, 0.215, [1320, 1420, 1640, 2090, 2420, 2540, 2510, 2460, 2160], 1),
        (0.425, 0.096, [2300, 2350, 1980, 1550, 1360], 0.68),
        (0.537, 0.068, [1820, 2030, 1620, 1600], 0.45),
    ],
    [(0, 0.235, [2920, 2910, 2610, 2080, 2020, 2320], 1), (0.30, 0.14, [2800, 2720, 2330, 2100], 0.7)],
    [
        (0, 0.09, [1870, 1980, 2390, 2610], 1),
        (0.108, 0.065, [2430, 1710, 1580], 0.72),
        (0.22, 0.08, [1620, 2200, 2420], 0.77),
        (0.31, 0.06, [2230, 1420], 0.45),
    ],
    [
        (0, 0.38, [1200, 1350, 1480, 1460, 1420, 1430, 1420, 1370, 1300, 840], 1),
        (0.465, 0.195, [1050, 1140, 1160, 1160, 1010], 0.75),
    ],
    [(j * 0.078, 0.058, [2900, 3150, 2870, 2090], 0.8 - 0.068 * j) for j in range(7)],
]


def bird(kind, pitch=1.0, stretch=1.0):
    paths = CALLS[kind]
    y = np.zeros(samples((paths[-1][0] + paths[-1][1] + 0.04) * stretch), "f")
    for start, dur, contour, v in paths:
        d = dur * stretch
        p = Paper(d, 512)
        t = p.t
        s = unit(t / d)
        f = PchipInterpolator(np.linspace(0, 1, len(contour)), contour)(s) * pitch
        f *= 1 + 0.009 * np.sin(TAU * t * rand(24, 40)) + 0.003 * rng.normal(size=len(t))
        env = v * np.sin(np.pi * s) ** 0.69 * (0.91 + 0.09 * np.sin(51 * t + 2))
        p.stroke(f, env)
        p.stroke(f * 2.008, env * (0.085 + 0.09 * s))
        p.stroke(f * 3, env * 0.023)
        p.mist(f * 1.05, 0.15 * f, 0.105 * env)
        i = samples(start * stretch)
        y[i : i + p.length] += p.read()
    return y


def drop(freq, d=0.12, mode=0):
    p = Paper(d, 512 if freq > 600 else 1024)
    t = p.t
    e = ramp(t, 0, d, 0.002, d * 0.42) * np.exp(-t * 4 / d)
    f = (
        freq * (1 + 0.39 * (1 - np.exp(-t * 22 / d)))
        if mode == 0
        else freq * (1 + 0.95 * np.exp(-t * 17 / d))
    )
    p.stroke(f, e)
    p.stroke(f * 1.59, 0.25 * e)
    p.mist(2.1 * freq, 1.14 * freq, 0.63 * e * np.exp(-t * 70))
    return p.read()


def wash(seconds, kind, side):
    # Cloud shapes at three different scales. Short tiles overlap by half.
    d = 2.4
    y = np.zeros(samples(seconds), "f")
    for j in range(-1, int(seconds / (d / 2)) + 1):
        p = Paper(d, 4096 if kind == 0 else 2048)
        t = p.t
        u = t + j * d / 2
        shift = np.sin(1.83 * u + 0.5 * side) + 0.5 * np.sin(4.8 * u + side)
        if kind == 0:
            p.mist(108 + 22 * shift, 70, 1, 35, 460)
            p.mist(275 + 52 * shift, 90, 0.36, 60, 810)
            p.mist(630 + 138 * shift, 174, 0.11, 130, 1530)
        if kind == 1:
            p.mist(396 + 80 * shift, 216, 0.84, 100, 1360)
            p.mist(888 + 127 * shift, 354, 0.67, 200, 2400)
            p.mist(1880 + 370 * shift, 485, 0.31, 350, 4200)
        if kind == 2:
            p.mist(1700 + 320 * shift, 750, 0.8, 600, 5300)
            p.mist(4470 + 440 * shift, 1550, 0.61, 1350, 10500)
            p.mist(9460, 2400, 0.32, 3700, 16800)
        seg = p.read() * np.sin(np.pi * unit(np.arange(p.length) / p.length))
        i = samples(j * d / 2)
        y[max(i, 0) : min(i + len(seg), len(y))] += seg[max(0, -i) : min(len(seg), len(y) - i)]
    y = aircut(y, [48, 124, 940][kind])
    return y / rms(y)


def forest(beats, rich=True):
    # Four independent wind and brook layers plus a moving surface of rain.
    seconds = beats * B
    layers = []
    for k in [0, 1, 1, 2]:
        x = blank(beats)
        for c in range(2):
            w = wash(seconds, k, c)
            t = np.arange(len(w)) / SR
            a = rand(0, TAU)
            x[:, c] = w * (
                0.89 + 0.17 * np.sin(t * 1.7 + a) + 0.15 * np.sin(t * 0.65 + a) + 0.09 * np.sin(t * 3.8)
            )
        layers.append(x)
    sky = blank(beats)
    for j in range(int(seconds * (22 if rich else 8))):
        f = 2 ** rand(8.25, 12.5)
        place(
            sky,
            rand(0, beats),
            drop(f, rand(0.04, 0.155)),
            rand(0.02, 0.42) ** 2 * 0.43,
            rand(-0.97, 0.97),
        )
    if rich:
        for j in range(int(seconds * 1.03)):
            place(
                sky,
                rand(0, beats),
                bird(int(rng.integers(5)), rand(0.62, 1.72), rand(0.68, 1.6)),
                rand(0.009, 0.045),
                rand(-0.93, 0.93),
            )
        for j in range(int(seconds * 2.1)):
            d = rand(0.18, 1.05)
            p = Paper(d, 1024)
            t = p.t
            f = rand(3510, 7300) * (1 + 0.012 * np.sin(41 * t))
            e = np.sin(np.pi * unit(t / d)) ** 0.7 * (0.5 + 0.5 * np.sin(TAU * rand(17, 61) * t)) ** 3
            p.stroke(f, e)
            p.mist(f, 95, 0.28 * e)
            place(sky, rand(0, beats), p.read(), rand(0.002, 0.012), rand(-0.95, 0.95))
    return layers, sky


# I. The expanding brush splits into curved filaments, resolves to a scale
# tone, then opens again. Each pass occupies a narrower band of time.
def seed(note, d, spread):
    p = Paper(d, 1024)
    t = p.t
    u = unit(t / d)
    f = hz(note)
    bell = np.sin(np.pi * u) ** 0.84
    for j in range(-3, 4):
        curve = (0.027 + 0.93 * (2 * u - 1) ** 2) * spread
        q = f * 2 ** (j * curve / 5 + 0.045 * np.sin(5 * np.pi * u + j) * (1 - u))
        p.stroke(q, bell * (0.46 if j == 0 else 0.155) * (1 + 0.31 * np.cos((j * 7 + 16) * u)))
    p.stroke(f * (2.71 - 1.71 * u**0.43), 0.14 * bell**2)
    p.mist(f * (1 + 0.6 * u), 0.13 * f, 0.18 * bell)
    return p.read()


def opening():
    randomize(1)
    x = blank(SONG + 1)
    call = bird(0)
    place(x, 0.28, call, 0.123, -0.12)
    for beat, k, n, s, v, pan in [
        (2.4, 1, 0.91, 0.89, 0.058, 0.64),
        (3.62, 2, 0.9, 1.03, 0.074, -0.68),
        (5.1, 0, 0.86, 1.17, 0.077, 0.29),
        (5.83, 4, 1.22, 0.93, 0.035, -0.4),
        (6.81, 3, 0.72, 1.32, 0.093, -0.15),
    ]:
        place(x, beat, bird(k, n, s), v, pan)
    for i in range(67):
        b = 7 + 31 * np.sqrt(rand())
        place(
            x,
            b,
            bird(int(rng.integers(5)), rand(0.6, 1.35), rand(0.57, 1.46)),
            rand(0.014, 0.053),
            rand(-0.99, 0.99),
        )
    for i in range(2):
        w = wash(39 * B, i, 0)
        t = np.arange(len(w)) / SR / B
        place(x, 0, w, ease((t - 1.2) / 11) * (0.008 + 0.015 * ease((t - 18) / 20)), 0.52 - i)
    scale = [0, 2, 4, 7, 9, 11]
    for layer, (start, step, d, base, amp) in enumerate(
        [
            (11, 1.5, 4.4, 36, 0.149),
            (18, 1, 3.3, 48, 0.093),
            (23.5, 0.75, 2.7, 48, 0.078),
            (28, 0.5, 1.65, 48, 0.066),
            (32, 0.333333, 1.12, 60, 0.057),
            (35, 0.25, 0.88, 60, 0.048),
        ]
    ):
        for j, b in enumerate(np.arange(start, 38.5, step)):
            note = base + 12 * (j // 6) + scale[j % 6]
            pan = 0.82 * np.sin(j * 1.53 + layer * 1.2)
            place(
                x, b, seed(note, d * B, rand(0.51, 1.35)), amp * (1 - 0.32 * unit((note - 66) / 22)), pan
            )
    # A low pressure wave underneath the rising lattice.
    p = Paper(15 * B, 4096)
    u = unit(p.t / (15 * B))
    p.stroke(hz(24 + 12 * u**2), 0.14 * u**1.3)
    p.mist(120 + 1250 * u**3, 100 + 780 * u, 0.114 * u**3)
    place(x, 24, p.read())
    x = room(x, 0.31, 2.25)
    t = np.arange(len(x)) / SR / B
    x *= ((1 - ease((t - 38.43) / 0.07)) * (1 + 0.35 * ease((t - 31) / 7)))[:, None]
    # Copy the original call including its exact reflections.
    a = samples(40 * B)
    m = min(samples(2.3 * B), len(x) - a)
    x[a : a + m] = x[:m] * ease(np.arange(m)[::-1] / (0.22 * B * SR))[:, None]
    return x


# II. Measured phrase centers, with the short turns written as separate notes.
# Each row gives beat, pitch, length, weight. The last C releases into a scoop.
VOICE = [
    (0, 57, 1, 0.96),
    (1, 55, 0.97, 0.88),
    (2, 57, 0.32, 0.57),
    (2.33, 59, 0.34, 0.75),
    (2.67, 57, 0.33, 0.79),
    (3, 55, 0.69, 0.76),
    (4, 57, 1, 1),
    (5, 55, 0.98, 0.9),
    (6, 57, 0.32, 0.56),
    (6.33, 59, 0.33, 0.78),
    (6.66, 57, 0.34, 0.74),
    (7, 55, 0.55, 0.82),
    (8, 52, 1, 0.96),
    (9, 50, 1, 0.78),
    (10, 52, 0.34, 0.61),
    (10.34, 53, 0.32, 0.65),
    (10.66, 52, 0.34, 0.88),
    (11, 50, 0.57, 0.71),
    (12, 52, 1, 0.99),
    (13, 50, 0.97, 0.87),
    (14, 52, 0.32, 0.62),
    (14.32, 53, 0.37, 0.68),
    (14.69, 52, 0.31, 0.85),
    (15, 50, 0.48, 0.72),
    (16, 57, 1, 1),
    (17, 55, 1, 0.91),
    (18, 57, 0.33, 0.62),
    (18.33, 59, 0.33, 0.78),
    (18.66, 57, 0.34, 0.74),
    (19, 55, 0.68, 0.83),
    (20, 57, 1, 0.98),
    (21, 55, 1, 0.86),
    (22, 57, 0.38, 0.57),
    (22.51, 55, 0.98, 0.71),
    (24, 52, 1, 1),
    (25, 50, 0.97, 0.84),
    (26, 52, 0.36, 0.58),
    (26.36, 53, 0.26, 0.56),
    (26.62, 52, 0.37, 0.78),
    (27, 50, 0.46, 0.69),
    (28, 52, 1, 0.91),
    (29, 50, 0.7, 0.74),
    (30, 52, 0.33, 0.56),
    (30.33, 53, 0.34, 0.65),
    (30.67, 52, 0.33, 0.86),
    (31, 50, 0.42, 0.73),
    (31.45, 48, 0.24, 0.62),
    (31.72, 48, 0.26, 0.73),
    (32, 48, 1.39, 0.92),
    (33.4, 48, 0.26, 0.58),
    (33.67, 48, 0.31, 0.67),
    (34, 50, 1.39, 0.93),
    (35.4, 50, 0.25, 0.57),
    (35.66, 48, 0.33, 0.64),
    (36, 52, 1.4, 0.97),
    (37.4, 50, 0.26, 0.57),
    (37.67, 50, 0.32, 0.65),
    (38, 53, 1.37, 0.96),
    (39.39, 52, 0.26, 0.65),
    (39.66, 53, 0.34, 0.74),
    (40, 55, 1.37, 0.99),
    (41.41, 52, 0.25, 0.55),
    (41.68, 55, 0.31, 0.71),
    (42, 57, 0.97, 1.0),
    (43.45, 55, 0.31, 0.98),
    (43.76, 57, 0.23, 0.73),
    (44, 59, 1.36, 1),
    (45.4, 57, 0.26, 0.61),
    (45.66, 59, 0.34, 0.83),
    (46, 60, 6.40, 1.03),
    (52.4, 59, 0.25, 0.65),
    (52.65, 57, 0.28, 0.57),
    (53, 60, 0.48, 0.74),
]
GUITAR = {
    "C": (36, 48, 52, 55, 60, 64),
    "Fmaj7": (41, 48, 53, 57, 60, 64),
    "G": (43, 47, 50, 55, 59, 67),
    "Dm7": (38, 50, 57, 60, 65),
    "Am": (33, 45, 52, 57, 60, 64),
    "Em": (40, 47, 52, 55, 59, 64),
    "Cadd9": (36, 48, 55, 60, 62, 64),
}
CHANGES = [
    (0, "C"),
    (8, "Fmaj7"),
    (16, "C"),
    (24, "Fmaj7"),
    (32, "Fmaj7"),
    (34, "C"),
    (36, "G"),
    (38, "Dm7"),
    (40, "Am"),
    (42, "Fmaj7"),
    (44, "Em"),
    (46, "C"),
    (52, "Cadd9"),
    (54, "C"),
    (56, None),
]


def flight(t, b, n, d, prev):
    offset = (prev - n) * (0.65 if abs(prev - n) <= 4 else 0.24)
    scoop = offset * (1 - ease(t / min(0.122, d * 0.46)))
    if b in [0, 4, 8, 20, 24, 38, 40, 46]:
        scoop -= 1.18 * np.exp(-t / 0.057)
    vib = (0.058 + 0.105 * ease((t - 0.12) / 0.32)) * np.sin(
        TAU * (4.83 * t + 0.08 * np.sin(t * 6) + 0.121 * b)
    )
    return hz(n + scoop + vib - 0.09 * ease((t - d + 0.115) / 0.12))


def reed(b, n, beats, prev):
    # A chest tone, two whistling cavities, and air that travels between them.
    d = beats * B
    p = Paper(d + 0.14, 2048)
    t = p.t
    u = unit(t / d)
    f = flight(t, b, n, d, prev)
    e = ramp(t, 0, d + 0.052, min(0.044, 0.19 * d), min(0.124, 0.46 * d + 0.03))
    e *= 0.79 + 0.21 * np.exp(-t * 6) + 0.061 * np.sin(t * 15) + 0.038 * np.sin(39 * t)
    if beats > 3:
        e *= line(u, [(0, 1), (0.22, 0.78), (0.65, 1.11), (1, 0.81)])
    p.stroke(f, 0.35 * e)
    p.stroke(f * 2, e * (0.645 + 0.12 * np.cos(t * 5.8)))
    p.stroke(f * 3.001, e * (0.23 + 0.13 * np.sin(3.14 * u)))
    p.stroke(f * 4.003, e * (0.31 + 0.11 * np.sin(11 * t)))
    p.stroke(f * (5 + 0.11 * np.exp(-t * 21)), e * (0.041 + 0.11 * np.exp(-t * 6)))
    p.stroke(f * (6.01 + 0.31 * np.exp(-t * 32)), e * 0.069)
    p.stroke(f * (2.006 + 0.38 * np.exp(-t * 18)), e * 0.13 * np.exp(-t * 4))
    # A fine descending beak mark folds into the fourth harmonic.
    p.stroke(f * 4 * (1 + 0.31 * np.exp(-t * 34) + 0.012 * np.sin(72 * t)), 0.31 * e * np.exp(-t * 10))
    p.stroke(f * 8 * (1 - 0.22 * np.exp(-t * 39) + 0.009 * np.sin(88 * t)), 0.11 * e * np.exp(-t * 8))
    p.mist(3.12 * f, 0.28 * f, e * 0.142)
    p.mist(6.5 * f, 1.12 * f, e * (0.078 + 0.15 * np.exp(-t * 11)))
    p.mist(2450 + 620 * np.sin(3 * u), 870, e * 0.026)
    return p.read()


def twig(n, d):
    p = Paper(d, 2048)
    t = p.t
    f = hz(n) * (1 + 0.019 * np.exp(-t * 39) + 0.0017 * np.sin(t * 21))
    env = ramp(t, 0, d, 0.005, d * 0.37)
    for j, (k, a, decay) in enumerate(
        [
            (1, 1, 2.65),
            (2, 0.49, 4),
            (3.006, 0.30, 6),
            (4.015, 0.145, 7),
            (5.42, 0.11, 15),
            (8.05, 0.06, 17),
        ]
    ):
        p.stroke(f * k, env * a * np.exp(-t * decay))
    p.stroke(f * (1 + 0.28 * np.exp(-t * 32)), env * 0.39 * np.exp(-11 * t))
    p.mist(1700, 1070, env * 0.5 * np.exp(-41 * t))
    return p.read()


def knock(deep):
    d = 0.37 if deep else 0.19
    p = Paper(d, 1024)
    t = p.t
    e = ramp(t, 0, d, 0.003, d * 0.54) * np.exp(-t * 4 / d)
    f = (58 if deep else 232) * (1 + 1.8 * np.exp(-t * 38))
    p.stroke(f, e)
    p.stroke(f * 1.74, e * 0.37)
    p.mist(483 if deep else 1600, 280 if deep else 880, e * (0.26 if deep else 1.2))
    p.mist(5200, 2100, e * 0.21)
    return p.read()


def music():
    randomize(2)
    g = blank(61)
    v = blank(61)
    rhythm = blank(61)
    for (b, ch), (end, _) in pairwise(CHANGES):
        chord = GUITAR[ch]
        for j in range(b, end):
            k = (j - b) % 4
            if j >= 54:
                continue
            if k in [0, 2]:
                bass = chord[0] if k == 0 else chord[0] + 7
                place(g, j, twig(bass, 1.95 * B), 0.122 if k == 0 else 0.075, 0.01)
                if k == 0:
                    p = Paper((end - b + 0.28) * B, 4096)
                    t = p.t
                    for i, n in enumerate(chord[1:]):
                        e = ramp(t, 0.024 * i, p.t[-1], 0.32, 0.38) * (0.86 + 0.14 * np.sin(t * 6 + i))
                        p.mist(hz(n), 11, e * 0.019, 50, 620)
                        p.stroke(hz(n) * 1.004, e * 0.013)
                    place(g, j, p.read(), 1, 0.41 if b % 16 else -0.41)
            # A thumb stroke, a rake, and an answer from droplets on the other bank.
            picks = [(0, range(1, len(chord)), [1, 0.63, 0.87, 0.56][k])]
            if (j % 2 == 1 or j % 8 == 4) and j < 52:
                picks.append((0.58, [-1, -2, -3], 0.42))
            for off, indices, a in picks:
                for m, i in enumerate(indices):
                    start = j + off + 0.024 * m + rand(-0.009, 0.009)
                    dur = min(1.7, (end - start + 0.28) * B)
                    place(
                        g,
                        start,
                        twig(chord[i] + rand(-0.033, 0.033), dur),
                        a * rand(0.057, 0.084),
                        (-0.38 if off == 0 else 0.49) + 0.045 * m,
                    )
            if j % 2 == 0 and j < 52:
                place(g, j + 0.66, drop(hz(chord[-2] + 12) / 1.285, 0.24), 0.045, 0.67)
            if j % 4 == 3 and j < 32:
                place(g, j + 0.72, twig(chord[-1] + 12, 0.43), 0.039, 0.55)
    prev = 55
    for b, n, d, a in VOICE:
        place(v, b + 0.025, reed(b, n, d, prev), 0.147 * a, 0.07 * np.sin(0.4 * b))
        if b in [3, 7, 11, 15, 19, 23, 27, 29, 42, 53]:
            place(
                v,
                b + 0.37,
                bird(2 if b % 8 == 3 else 1, hz(n) * 4 / 1900, 0.69),
                0.024,
                0.71 if b % 8 == 3 else -0.67,
            )
        prev = n
    # A high, irregular double enters on the second pass like an answering bird.
    for b, n, d, a in VOICE:
        if 16 <= b < 32 or 39 < b < 46:
            p = Paper(d * B + 0.075, 1024)
            t = p.t
            u = unit(t / (d * B + 0.073))
            f = hz(n + 24) * (1 + 0.108 * np.exp(-t * 27) - 0.086 * u**8 + 0.012 * np.sin(t * 54))
            e = np.sin(np.pi * u) ** 0.78 * (0.8 + 0.2 * np.sin(34 * t))
            p.stroke(f, e)
            p.stroke(2.01 * f, 0.135 * e)
            p.mist(1.5 * f, 245, 0.19 * e)
            place(v, b + 0.084, p.read(), 0.038 * a, 0.49 * np.sin(b / 4))
    for j in range(54):
        k = j % 4
        dyn = (0.56 + 0.44 * ease((j - 2) / 12)) * (1 - 0.74 * ease((j - 47) / 6))
        if k in (0, 2):
            place(rhythm, j, knock(True), 0.182 * dyn, 0.015)
        if k in (1, 3):
            place(rhythm, j + 0.009, knock(False), 0.074 * dyn, -0.18)
            for z in range(13):
                place(
                    rhythm,
                    j + rand(0, 0.097),
                    drop(rand(1070, 4170), 0.1),
                    0.021 * dyn,
                    rand(-0.84, 0.84),
                )
        for off, a in [(0, 0.46), (0.56, 1), (0.79, 0.39)]:
            place(
                rhythm,
                j + off + rand(-0.014, 0.014),
                drop(rand(1780, 4900), rand(0.073, 0.17)),
                0.039 * a * dyn,
                rand(-0.83, 0.83),
            )
        if j % 8 in [6, 7] and j < 47:
            place(rhythm, j + 0.65, knock(True), 0.066, 0.06)
    for c in range(2):
        w = wash(59 * B, 2, c)
        t = np.arange(len(w)) / SR / B
        rhythm[: len(w), c] += w * (0.007 + 0.008 * np.sin(np.pi * t) ** 4) * ramp(t, 0, 58, 6, 5)
    return room(g, 0.255) * STRINGS + room(v, 0.32, 2.42) * LEAD + room(rhythm, 0.16, 1.38) * DRIZZLE


# III. The only input to both experiments is the same synthetic forest.
# A short preview, a complete stop, then the whole phrase.
def paths(length):
    t = np.arange(length) / SR / B
    v = np.zeros((length, 4), "f")
    pitch = np.zeros_like(v)
    for origin, stop in [(8, 16), (20, 76)]:
        prev = 55
        for b, n, d, a in VOICE:
            if origin + b >= stop:
                break
            i = max(0, samples((origin + b) * B))
            j = min(length, samples((origin + b + d + 0.08) * B))
            u = (t[i:j] - origin - b) * B
            e = ramp(u, 0, (d + 0.08) * B, min(0.068, d * B * 0.24), min(0.106, d * B * 0.38))
            pitch[i:j, 0] = flight(u, b, n, d * B, prev) * 2
            v[i:j, 0] = e * (0.67 + 0.33 * a)
            prev = n
        for (b, ch), (end, _) in pairwise(CHANGES):
            if b + origin >= stop or b >= 54:
                break
            g = GUITAR[ch]
            for c, n in enumerate((g[0], g[2], g[-1]), 1):
                start = origin + b + (c - 1) * 0.074
                i, j = samples(start * B), samples((origin + end) * B)
                u = t[i:j] - start
                p = hz(n)
                pitch[i:j, c] = p * (1 - 0.047 * np.exp(-u * 6) + 0.004 * np.sin(u * 5 + c))
                v[i:j, c] = ramp(u, 0, origin + end - start, 0.3, 0.38) * (0.93 + 0.07 * np.cos(TAU * u))
    # Time where no particle follows the score. Air and rain continue.
    opening = ramp(t, 8, 16, 1.7, 0.43)
    theme = ramp(t, 20, 74, 1.05, 1.54)
    gate = opening + theme
    gate *= 1 - ramp(t, 34.64, 36.1, 0.27, 0.19)
    v *= gate[:, None]
    return pitch, v


def travel(x, f, amount, span, seconds):
    """Build a moving displacement map in samples. For each overlapping
    patch, scan back and forth through a small piece of the source.
    The sine controls the *address* only. Samples always come from the field.
    A stationary patch has constant zero displacement, so y(t) = x(t).
    """
    length = len(x)
    h = samples(seconds / 2)
    w = np.sin(np.arange(2 * h) * np.pi / (2 * h)) ** 2
    phi = TAU * np.cumsum(f, dtype="d") / SR
    sweep = np.sin(phi)
    out = x.copy()
    radius = samples(span)
    for center in range(h, length - h, h):
        a = center - h
        b = center + h
        if np.max(amount[a:b]) <= 0:
            continue
        # Find strong local changes in the brook, orient each patch in
        # the direction of increasing pressure so the first cycle lines up.
        g = np.arange(center - h // 3, center + h // 3, 4)
        left = x[g - radius]
        right = x[g + radius]
        delta = right - left
        target = g[np.argmax(abs(delta))]
        sign = np.sign(x[target + radius] - x[target - radius])
        idx = target + sign * radius * sweep[a:b]
        k = idx.astype(int)
        scan = x[k] + (idx - k) * (x[k + 1] - x[k])
        # Match the local level to the untouched texture, so motion can
        # be heard without relying on a jump in loudness.
        scan -= scan.mean()
        scan *= min(1.1, 1.14 * rms(x[a:b]) / rms(scan))
        # Only the fraction of particles in flight is replaced.
        out[a:b] += ((scan - x[a:b]) * w * amount[a:b]).astype("f")
    return out


def scan(layers, sky, f, v, amount):
    # Different currents share the same score. Nothing is synthesized here.
    low, brook, eddy, leaves = layers
    out = sky * 0.84 + leaves * 0.018
    for ear in (0, 1):
        other = 1 - ear
        sources = [brook[:, ear], low[:, ear], eddy[:, ear], eddy[:, other]]
        for k, (src, depth, size, gain) in enumerate(
            zip(
                sources,
                [0.000405, 0.00174, 0.00059, 0.000342],
                [0.103, 0.236, 0.171, 0.143],
                [0.041, 0.04, 0.021, 0.016],
            )
        ):
            sig = travel(src, f[:, k], v[:, k] * amount, depth, size) if amount else src
            out[:, ear] += gain * sig
    return aircut(out, 41)


def ears(field, f, v):
    # A second experiment. Conjugate phase rotations in the two ears
    # leave *each* input pixel's magnitude alone. The brush follows harmonics.
    # Most rain is shared. Some turns sideways only inside the pitch masks.
    n = 8192
    h = n // 8
    win = signal.windows.hann(n, sym=False).astype("f")
    bins = np.arange(n // 2 + 1) * SR / n
    mono = field.mean(1)
    side = (field[:, 0] - field[:, 1]) * 0.5
    y = np.zeros_like(field)
    for a in range(-n + h, len(y), h):
        l = max(a, 0)
        r = min(a + n, len(y))
        w = win[l - a : r - a]
        i = int(np.clip(a + n // 2, 0, len(y) - 1))
        if max(v[i]) == 0:
            y[l:r, 0] += mono[l:r] * w * w / 3
            y[l:r, 1] += mono[l:r] * w * w / 3
            continue
        brush = np.zeros(n // 2 + 1)
        for c in range(4):
            fundamental = f[i, c]
            if fundamental < 25 or v[i, c] == 0:
                continue
            for harmonic in range(1, [5, 3, 2, 2][c] + 1):
                center = fundamental * harmonic
                width = max(15, center * 0.052)
                band = np.exp(-0.5 * ((bins - center) / width) ** 4)
                brush = np.maximum(brush, v[i, c] * [1, 0.66, 0.51, 0.57][c] * band / (harmonic**0.18))
        phase = np.exp(1j * (np.pi * 0.495) * brush)
        z = fft.rfft(mono[l:r] * w, n)
        for c, q in enumerate([phase, phase.conj()]):
            y[l:r, c] += fft.irfft(z * q, n)[: len(w)] * w / 3
    y[:, 0] += 0.27 * side
    y[:, 1] -= 0.27 * side
    return y * 1.25


def align(field, f, v):
    """Paint only phase into a complex spectrogram. The magnitude of every
    input pixel remains fixed. When motion ceases the untouched phases give
    back the field. The final audio can show lines under a longer FFT.
    """
    n = 512
    h = n // 8
    window = signal.windows.hann(n, sym=False).astype("f")
    bins = np.arange(n // 2 + 1) * SR / n
    centers = np.arange(0, len(field), h)
    rates = f[centers].astype("d")
    weight = v[centers]
    phi = TAU * h / SR * (np.cumsum(rates, axis=0) - 0.5 * rates)
    pad = np.pad(field, ((n // 2, n // 2), (0, 0)))
    out = np.zeros_like(pad)
    parity = (-1.0) ** np.arange(n // 2 + 1)
    for a in range(0, len(centers), 768):
        sel = slice(a, a + 768)
        idx = centers[sel, None] + np.arange(n)
        # Compete for pixels. One ridge owns a pixel at any given time.
        mask = np.zeros((len(idx), len(bins)))
        angle = np.zeros_like(mask)
        for c in [0, 1, 2, 3]:
            for k in range(1, [6, 4, 3, 2][c] + 1):
                u = rates[sel, c, None] * k
                d = (bins - u) / (SR / n)
                m = (
                    weight[sel, c, None]
                    * [1, 0.77, 0.70, 0.73][c]
                    * np.exp(-0.5 * (d / 0.97) ** 2)
                    * k ** (-0.26)
                )
                m[:, 0] = 0
                m[:, -1] = 0
                take = m > mask
                mask[take] = m[take]
                theta = phi[sel, c, None] * k + 1.37 * k * k + 2.29 * c
                angle = np.where(take, theta, angle)
        for ear in range(2):
            z = fft.rfft(pad[idx, ear] * window, axis=1)
            # Take the shortest arc around the circle to the new phase.
            change = np.angle(np.exp(1j * (angle + ear * 0.29)) * parity * z.conj())
            moved = z * np.exp(1j * mask * change)
            assert np.max(abs(abs(moved) - abs(z))) < 0.0001
            patch = fft.irfft(moved, axis=1) * window / 3
            for offset in range(n // h):
                p = patch[offset :: n // h].reshape(-1)
                i = (a + offset) * h
                out[i : i + len(p), ear] += p
    return out[n // 2 : n // 2 + len(field)]


def finale():
    randomize(3)
    duration = END - WOODS
    layers, sky = forest(duration)
    # A last call at the edge of the clearing, away from the center.
    place(sky, 79.6, bird(0), 0.108, 0.48)
    f, v = paths(len(sky))
    dry = scan(layers, sky, f, v, 0)
    moving = scan(layers, sky, f, v, MOTION)
    phase = align(dry, f, v * MOTION)
    stereo = ears(dry, f, v * MOTION)
    t = np.arange(len(sky)) / SR / B
    tail = (1 - ease((t - 78) / 6))[:, None]
    return [s * tail for s in (moving, dry, phase, stereo)]


def limit(x):
    # Smooth shoulder only at high peaks. All versions share the same curve.
    a = np.abs(x)
    z = np.sign(x) * (0.62 + 0.245 * np.tanh((a - 0.62) / 0.245))
    return np.where(a > 0.62, z, x).astype("f")


def arrange():
    print("Painting the first call and the ascent", flush=True)
    intro = opening()
    t = np.arange(len(intro)) / SR / B
    intro *= line(
        t, [(0, 1.22), (7, 1.22), (14, 1), (26, 1), (37, 0.79), (39, 0.79), (40, 1.22), (45, 1.22)]
    )[:, None]
    print("Playing the vocal and guitar score", flush=True)
    song = music()
    t = np.arange(len(song)) / SR / B
    song *= line(
        t, [(0, 0.92), (8, 0.96), (16, 1.015), (29, 0.97), (32, 0.96), (46, 1.10), (52, 1), (56, 0)]
    )[:, None]
    print("Building the forest and moving its samples", flush=True)
    versions = finale()
    piece = blank(END)
    place(piece, 0, intro)
    place(piece, SONG, song)
    i = samples(WOODS * B)
    # Use reversed air from the same bank to join the song to the forest.
    n = samples(4.5 * B)
    join = versions[1][:n][::-1] * ease(np.linspace(0, 1, n))[:, None]
    piece[i - n : i] += join * 1.41
    original = versions[1]
    for j, x in enumerate(versions):
        # The original surface flows into each test, including the headphone one.
        if j == 3:
            w = ease(np.arange(len(x)) / (0.45 * SR))[:, None]
            x = w * x + (1 - w) * original
        versions[j] = limit(1.41 * x)
    tail = piece[i:]
    n = min(len(versions[0]), len(tail))
    tail[:n] = versions[0][:n]
    piece[:i] = limit(piece[:i])
    assert np.max(abs(piece)) < 0.87 and np.all(np.isfinite(piece))
    assert np.max(abs(piece[samples(38.6 * B) : samples(40 * B)])) == 0
    assert np.allclose(versions[0][: samples(7 * B)], versions[1][: samples(7 * B)])
    return piece, versions


# A listening print made with long windows for the bass and short ones for calls.
# This view measures the finished sound. The synthesis canvases are Paper.z above.
def spectrum(x, width, height, low=48, high=14500):
    t = np.linspace(0, len(x) - 1, width).astype(int)
    freq = np.geomspace(high, low, height)
    values = np.zeros((height, width), "f")
    for lo, hi, n in [(0, 400, 8192), (400, 1750, 4096), (1750, 15000, 1536)]:
        rows = np.flatnonzero((freq >= lo) & (freq < hi))
        if not len(rows):
            continue
        w = np.hanning(n).astype("f")
        ix = freq[rows] * n / SR
        k = ix.astype(int)
        blend = ix - k
        # A small stereo offset avoids spectral cancellation at the center.
        data = np.pad(x[:, 0] * 0.58 + x[:, 1] * 0.42, (n // 2, n // 2))
        for a in range(0, width, 256):
            center = t[a : a + 256]
            y = data[center[:, None] + np.arange(n)]
            z = np.abs(fft.rfft(y * w, axis=1)) * 4 / n
            values[rows, a : a + len(y)] = (z[:, k] * (1 - blend) + z[:, k + 1] * blend).T
    db = 20 * np.log10(1e-8 + values) + 3.35 * np.log2(freq[:, None] / 400)
    q = unit((db + 79) / 56)
    q = 0.87 * q + 0.13 * gaussian_filter1d(q, 2, axis=1)
    colors = ["081918", "0a2325", "103739", "19605a", "399a83", "9cd6ac", "f2de92", "ff995c", "fff4cd"]
    stops = [0, 0.16, 0.32, 0.44, 0.56, 0.68, 0.8, 0.91, 1]
    rgb = np.array([list(bytes.fromhex(c)) for c in colors])
    image = np.stack([np.interp(q, stops, c) for c in rgb.T], axis=2)
    return Image.fromarray(np.uint8(image))


def stamp(t):
    t = round(t)
    return f"{t // 60}:{t % 60:02d}"


def print_score(piece, versions):
    W, H = 3000, 1650
    paper = Image.new("RGB", (W, H), "#081918")
    pen = ImageDraw.Draw(paper)
    cream = "#f7edd3"
    green = "#a8ceba"
    orange = "#ffac76"

    def write(x, y, s, size, c=cream, face="Arial", anchor="la"):
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Supplemental/" + face + ".ttf", size)
        except OSError:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", size)
            except OSError:
                font = ImageFont.load_default(size=size)
        pen.text((x, y), s, c, font=font, anchor=anchor)

    write(123, 48, "Canopy", 131, cream, "Georgia")
    key = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"][TRANSPOSE % 12]
    write(W - 125, 109, f"{BPM} BPM     /     {key} MAJOR     /     {stamp(END * B)}", 33, green, anchor="ra")
    ox = 150
    width = 2700
    ht = 640
    main = spectrum(piece, width, ht)
    paper.paste(main, (ox, 293))
    for freq in [100, 500, 2000, 8000]:
        y = 293 + round(ht * np.log(14500 / freq) / np.log(14500 / 48))
        write(ox - 18, y, str(freq) if freq < 1000 else f"{freq // 1000}k", 25, green, anchor="rm")
        pen.line((ox - 9, y, ox, y), green, 2)
    write(ox - 18, 292, "Hz", 21, green, anchor="rm")
    for b, title in [(0, "I     First call"), (SONG, "II     Promenade"), (WOODS, "III     Motion")]:
        x = ox + round(b / END * width)
        write(x, 224, title, 37, cream, "Georgia")
        pen.line((x, 280, x, 944), cream, 2)
        write(x, 958, stamp(B * b), 25, green)
    write(ox + width, 958, stamp(B * END), 25, green, anchor="ra")
    for j, (y, label, desc) in enumerate(
        [
            (piece[: samples(1.03)], "01     One call", "Four strokes, with air around the edges."),
            (
                versions[1][samples(20 * B) : samples(28 * B)],
                "02     Still",
                "The brook, leaves, rain and birds.",
            ),
            (
                versions[0][samples(20 * B) : samples(28 * B)],
                "03     Moving",
                "The same water carries the first phrase.",
            ),
        ]
    ):
        x = ox + 918 * j
        write(x, 1064, label, 40, orange, "Georgia")
        paper.paste(spectrum(y, 864, 317, 900, 8100) if j == 0 else spectrum(y, 864, 317), (x, 1142))
        write(x, 1501, desc, 31, cream)
    paper.save(OUT / "Canopy.png")
    return main


PLAYER = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Canopy · 108 BPM</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--ink:#081918;--gold:#ffb27d;--text:#fff2d7;--sage:#a9c8b8;--line:#2d4640}
body{margin:0;background:var(--ink);color:var(--text);font:16px/1.55 -apple-system,BlinkMacSystemFont,Arial,sans-serif}
main{max-width:1230px;width:90%;margin:auto;padding:clamp(20px,4.3vh,60px) 0 50px}
header,.bar,.chapters,.compare,.transport,.meta,.group,.notes{display:flex;align-items:center}
header,.bar,.compare{justify-content:space-between;gap:20px}
h1,h2,h3,p{margin:0}h1,h2,h3{font:normal 36px/1.15 Georgia,serif}
h1{font-size:clamp(54px,6.2vw,90px);letter-spacing:-.05em}
.meta,.counter,.label,.chapters small,.axis,summary{font:12px/1.4 ui-monospace,Menlo,monospace;letter-spacing:.1em;text-transform:uppercase}
.meta{gap:19px;white-space:nowrap;color:var(--sage)}
.meta i{width:4px;height:4px;background:var(--gold);border-radius:50%}
header svg{width:112px;height:56px;margin:0 0 -2px 24px}
button{background:none;border:0;color:inherit;padding:0;cursor:pointer;font:inherit;touch-action:manipulation}
button:focus-visible,summary:focus-visible,input:focus-visible{outline:2px solid var(--gold);outline-offset:5px}
.chapters{margin:32px 0 10px;align-items:stretch}
.chapters button{border-left:1px solid var(--line);padding:5px 0 5px 14px;text-align:left;font:20px Georgia,serif;display:flex;align-items:center;gap:14px}
.chapters button.active,.chapters button:hover{color:var(--gold);border-color:var(--gold)}
.chapters small{color:var(--sage);font-size:11px}
.cover{position:relative;height:clamp(195px,32vh,365px);background:#0a1d1d}
.cover img{display:block;height:100%;width:100%;pointer-events:none}
#ending{position:absolute;right:0;top:0;width:var(--p3)}
.rule{position:absolute;width:1px;top:0;bottom:0;background:#ffffef66}
#playhead{width:2px;background:#fff6de;box-shadow:0 0 12px #081918}
#playhead:before{content:'';position:absolute;left:-4px;top:-1px;width:10px;height:10px;background:#fff6de;clip-path:polygon(0 0,100% 0,50% 100%)}
input{position:absolute;inset:0;width:100%;height:100%;margin:0;opacity:0;cursor:crosshair}
.cover:focus-within{outline:1px solid var(--sage);outline-offset:4px}
.axis{position:absolute;right:calc(100% + 8px);font-size:10px;color:#86ad9e;transform:translateY(-50%);letter-spacing:0}
.bar{padding:18px 0 23px;border-bottom:1px solid var(--line)}
.transport{gap:18px}.counter{color:var(--sage);font-size:13px}.counter b{color:var(--text);font-weight:500}
#play{height:54px;width:54px;border-radius:50%;background:var(--text);color:var(--ink);display:grid;place-items:center}
#play:hover{background:var(--gold)}#play svg{width:23px;fill:currentColor}
#restart{line-height:1;display:grid;place-items:center;color:var(--sage);width:25px;height:42px}
#restart:hover{color:var(--text)}
#cue{font:italic 19px Georgia,serif;color:var(--sage);text-align:right}
.compare{padding-top:29px}.label{color:var(--gold);margin-bottom:8px}h2{font-size:31px}
.group{gap:5px;background:#122a27;padding:5px;border-radius:10px}
.group button{padding:10px 19px;color:#c6dfd1;border-radius:6px;font-size:15px}
.group button:hover{background:#1d3834}
.group [aria-pressed=true],.group [aria-pressed=true]:hover{background:var(--text);color:var(--ink)}
#desc{max-width:820px;margin-top:14px;color:#bdcfc5;font-size:16px;min-height:3em}
details{margin-top:23px;border-top:1px solid var(--line);padding-top:20px;color:var(--sage)}
summary{cursor:pointer;display:inline-flex;gap:13px;align-items:center}
summary::-webkit-details-marker{display:none}summary:before{content:'+';font-size:18px;color:var(--gold)}
details[open] summary:before{content:'×'}
.notes{align-items:start;gap:36px;margin:25px 0 10px}.notes div{flex:1}h3{font-size:23px;color:var(--text);margin-bottom:10px}
.notes p{margin-bottom:12px;font-size:15px}.notes strong{color:var(--text);font-weight:500}
@media(max-width:850px){
 .compare,.notes{flex-direction:column;align-items:flex-start;gap:17px}
 .axis{display:none}.chapters button{display:block;font-size:17px}.chapters small{display:block;margin-bottom:4px}
 .meta{font-size:10px;gap:10px}header svg{display:none}.group{width:100%}.group button{flex:1;white-space:nowrap;padding:11px 4px}
 .notes{gap:15px}#desc{min-height:0}
}
@media(max-width:530px){
 header{align-items:end;gap:4px}.meta{flex-direction:column;align-items:end;gap:1px;margin-bottom:7px}.meta i{display:none}
 .chapters{margin-top:21px}.chapters button{padding-left:6px;font-size:15px}.chapters small{font-size:10px}
 .cover{height:208px}.bar{gap:8px;flex-wrap:wrap;padding:15px 0}.transport{gap:12px}#cue{font-size:15px;max-width:35%}
 #play{width:45px;height:45px}.counter{font-size:11px;letter-spacing:0}
 h2{font-size:27px}.group button{font-size:14px}.compare{padding-top:22px}#desc{font-size:15px}
}
</style></head>
<body><main>
<header><h1>Canopy<svg viewBox="0 0 128 58" fill="none" stroke-linecap="round" aria-hidden="true">__BIRD__</svg></h1>
<div class="meta"><span>__BPM__ BPM</span><i></i><span>C major</span><i></i><span>Stereo</span></div></header>
<nav class="chapters" aria-label="Jump to a section">
<button class="active" style="width:var(--p1)"><small>0:00</small>First call</button>
<button style="width:var(--p2)"><small>__T2__</small>Promenade</button>
<button style="width:var(--p3)"><small>__T3__</small>Motion</button></nav>
<div class="cover">
<img src="data:image/jpeg;base64,__PRINT__" alt="Spectrogram of the whole piece. High notes are at the top. Bright marks are louder.">
<img id="ending" alt="" hidden style="display:none">
<div class="rule" style="left:var(--p1)"></div><div class="rule" style="left:calc(100% - var(--p3))"></div>
<div class="axis" style="top:10.4%">8k</div><div class="axis" style="top:34.7%">2k</div>
<div class="axis" style="top:59%">500</div><div class="axis" style="top:87.1%">100</div>
<div id="playhead" class="rule"></div>
<input type="range" id="seek" aria-label="Playback position" min="0" max="1000" step=".01" value="0">
</div>
<div class="bar"><div class="transport">
<button id="play" aria-label="Play"><svg viewBox="0 0 24 24"><path id="icon" d="M6 3L21 12L6 21Z"/></svg></button>
<button id="restart" aria-label="Return to start"><svg width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><path d="M3 3v5h5M3 8a7.2 7.2 0 1 1 1 6"/></svg></button>
<div class="counter"><b id="clock">0:00</b> &nbsp;/&nbsp; __TOTAL__</div></div><span id="cue">A single bird</span></div>
<section class="compare"><div><div class="label">Part III &nbsp; / &nbsp; Listening test</div><h2>Same forest, different motion</h2></div>
<div class="group" role="group" aria-label="Choose a version of the final section">
<button aria-pressed="true">Scan</button><button aria-pressed="false">Still</button><button aria-pressed="false">Phase</button><button aria-pressed="false">Two ears</button>
</div></section>
<p id="desc" aria-live="polite">Tiny pieces of water and wind play forward and backward at the speed of each note. Choose Still to stop the motion. Switching versions keeps your place in the phrase.</p>
<details><summary>Score and listening notes</summary>
<div class="notes">
<div><h3>First call</h3><p>The drawing begins with four curves. More birds answer across the stereo field. A rising scale pulls apart into clusters, then cuts to silence. The first call returns with its original echoes.</p><p>In the picture, the brightest lines are the loudest. Pitch rises from bottom to top. Click anywhere to listen from there.</p></div>
<div><h3>Promenade</h3><p>I traced the voice and guitar from 3:37 to 4:06 in your recording. The singing starts on A and G, turns through B, then answers on E and D. It climbs from C3 to a held C4. The second pass has a higher bird answering the lead.</p><p><strong>C &nbsp; Fmaj7 &nbsp; C &nbsp; Fmaj7</strong><br>Eight beats each. The F voicing has an audible E natural and a low C.</p><p><strong>Fmaj7 &nbsp; C &nbsp; G &nbsp; Dm7 &nbsp; Am &nbsp; Fmaj7 &nbsp; Em &nbsp; C</strong><br>Two beats per change, then the C rings out with a touch of D. The recorded pitches fit the open shapes. The actual capo position is uncertain.</p></div>
<div><h3>Motion</h3><p>The first phrase forms at __T4__, stops at __T5__ and returns at __T6__. Listen for the drops continuing in the same places as you change versions.</p><p>Scan moves small pieces of water. Phase turns the waves within selected frequency bands. Two ears shifts them in opposite directions in each ear. Use stereo headphones for this quieter effect.</p><p>All sounds were drawn in code. The recording supplied the score only.</p></div>
</div></details>
</main>
<script>
const $=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s));
const beat=60/__BPM__,start=__SONG__*beat,woods=__WOODS__*beat,duration=__END__*beat;
[ start, woods-start, duration-woods ].forEach((s,i)=>document.documentElement.style.setProperty('--p'+(i+1),s/duration*100+'%'));
const seek=$('#seek'),play=$('#play'),modes=all('.group button'),chapters=all('nav button');
seek.max=duration;
const audioData=__AUDIO__, prints=__VIEWS__;
const descriptions=[$('#desc').textContent,
'Only the original wind, rain, water, insects and distant calls remain. Switch back to Scan during a phrase to hear the water begin to sing.',
'Each pixel keeps its original brightness in the short spectrogram. Only the timing of the waves changes. Listen for a thin, buzzing outline of the voice.',
'Use stereo headphones. Opposite shifts in each ear make selected bands of rain feel wider. The melody is faint and may disappear through speakers.'];
let context,ready,tracks=[],sources=[],gains=[],mode=0,position=0,zero=0,playing=false,token=0;
function time(){return playing?Math.max(0,Math.min(duration,context.currentTime-zero)):position}
function fmt(t){const a=Math.floor(t+.0001);return Math.floor(a/60)+':'+String(a%60).padStart(2,'0')}
function stop(){
 token++;position=time();playing=false;
 for(const node of sources){try{node.stop()}catch(e){}}
 sources=[];gains=[];
}
async function run(at){
 stop();position=at>=duration?0:Math.max(0,at);const id=token;
 try {
 if(!context)context=new AudioContext({sampleRate:48000});
 await context.resume();
 if(!ready) ready=Promise.all(audioData.map(async text=>{
 const bytes=Uint8Array.from(atob(text),c=>c.charCodeAt(0));
 return context.decodeAudioData(bytes.buffer);
 }));
 tracks=await ready;
 if(token!==id)return;
 zero=context.currentTime+.023-position;
 tracks.forEach((buf,i)=>{
  const source=context.createBufferSource(),g=context.createGain(),offset=i===0?0:woods;
  source.buffer=buf;source.connect(g);g.connect(context.destination);
  g.gain.value=i===mode?1:0;
  if(position<woods && i===0 && mode!==0){
    g.gain.value=1;g.gain.setValueAtTime(1,zero+woods);g.gain.linearRampToValueAtTime(0,zero+woods+.035);
  }
  if(position<woods && i>0 && i===mode){
    g.gain.value=0;g.gain.setValueAtTime(0,zero+woods);g.gain.linearRampToValueAtTime(1,zero+woods+.035);
  }
  source.start(zero+Math.max(position,offset),Math.max(0,position-offset));sources.push(source);gains.push(g);
 });
 playing=true;
 } catch(e){$('#desc').textContent='Audio could not start here. Open this file in a recent browser or play Canopy.wav.';console.error(e)}
}
function toggle(){if(playing)stop();else run(position)}
play.onclick=toggle;
$('#restart').onclick=()=>{if(playing)run(0);else{stop();position=0}};
chapters.forEach((el,i)=>el.onclick=()=>run([0,start,woods][i]));
let dragging=false,resume=false;
seek.oninput=()=>{if(!dragging){resume=playing;stop();dragging=true}position=+seek.value};
seek.onchange=()=>{dragging=false;if(resume)run(position)};
function choose(k){
 mode=k;
 modes.forEach((el,i)=>el.setAttribute('aria-pressed',String(i===mode)));
 $('#desc').textContent=descriptions[k];
 const end=$('#ending');end.style.display=k?'block':'none';
 if(k)end.src='data:image/jpeg;base64,'+prints[k-1];
 if(time()<woods || time()>woods+74*beat){run(woods+20*beat);return}
 if(!playing){run(position);return}
 const now=context.currentTime;
 gains.forEach((g,i)=>{
 const p=g.gain;
 if(p.cancelAndHoldAtTime)p.cancelAndHoldAtTime(now);else{const current=p.value;p.cancelScheduledValues(now);p.setValueAtTime(current,now)}
 p.linearRampToValueAtTime(i===mode?1:0,now+.055);
 });
}
modes.forEach((b,i)=>b.onclick=()=>choose(i));
document.addEventListener('keydown',e=>{
 if(e.target.matches('input,button,summary')||e.altKey||e.ctrlKey||e.metaKey)return;
 if(e.code==='Space'){e.preventDefault();toggle()}
 if('1234'.includes(e.key)&&e.key.length===1)choose(+e.key-1);
});
function paint(){
 const t=time(),b=t/beat,idx=t<start?0:t<woods?1:2;
 if(t>=duration && playing)stop();
 $('#icon').setAttribute('d',playing?'M5 4H10V20H5ZM14 4H19V20H14Z':'M6 3L21 12L6 21Z');
 play.setAttribute('aria-label',playing?'Pause':'Play');
 $('#playhead').style.left=(100*t/duration)+'%';
 if(!dragging)seek.value=t;
 $('#clock').textContent=fmt(t);
 chapters.forEach((el,i)=>el.classList.toggle('active',idx===i));
 let cue=b<2.4?'A single bird':b<11?'The flock':b<38.5?'Rising scale':b<40?'Silence':b<__SONG__?'The first call returns':b<__SONG__+32?'Voice and water':b<__SONG__+46?'The climb':b<__WOODS__?'A held C':'The forest';
 const m=b-__WOODS__;
 if(idx===2 && mode!==1 && ((m>=8&&m<16)||(m>=20&&m<74&&!(m>=34.9&&m<35.9))))cue=['Scanning the water','','Waves in step','Between the ears'][mode];
 if(m>=79.5)cue='Last call';
 $('#cue').textContent=cue;
 requestAnimationFrame(paint)
}
paint();
</script></body></html>
"""


def jpeg(im):
    b = io.BytesIO()
    im.save(b, format="JPEG", quality=92, subsampling=0)
    return base64.b64encode(b.getvalue()).decode()


def encode(x):
    # A seek table in the temporary MP3 preserves encoder trim.
    # FLAC is a lossless fallback on machines without ffmpeg.
    if not shutil.which("ffmpeg"):
        buffer = io.BytesIO()
        sf.write(buffer, x, SR, format="FLAC", subtype="PCM_16")
        return base64.b64encode(buffer.getvalue()).decode()
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "part.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "f32le",
                "-ar",
                str(SR),
                "-ac",
                "2",
                "-i",
                "pipe:0",
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "256k",
                str(target),
            ],
            input=x.astype("<f").tobytes(),
            check=True,
        )
        return base64.b64encode(target.read_bytes()).decode()


def icon():
    paths = []
    for t, d, p, amp in CALLS[0]:
        u = np.linspace(0, 1, 64)
        f = PchipInterpolator(np.linspace(0, 1, len(p)), p)(u)
        coords = " ".join(
            f"{x:.1f},{y:.1f}" for x, y in zip(202 * (t + d * u) + 2, 53 - (f - 1300) * 0.036)
        )
        paths.append(f'<polyline points="{coords}" stroke="#ffb27d" opacity="{amp}" stroke-width="2.1"/>')
    return "".join(paths)


def player(piece, versions, main):
    swaps = [
        jpeg(spectrum(x, round(main.width * (END - WOODS) / END), main.height)) for x in versions[1:]
    ]
    key = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"][TRANSPOSE % 12]
    page = PLAYER.replace("C major", key + " major")
    data = {
        "BPM": BPM,
        "SONG": SONG,
        "WOODS": WOODS,
        "END": END,
        "TOTAL": stamp(END * B),
        "BIRD": icon(),
        "PRINT": jpeg(main),
        "VIEWS": json.dumps(swaps),
        "AUDIO": json.dumps([encode(x) for x in [piece, *versions[1:]]]),
    }
    for j, b in enumerate([SONG, WOODS, WOODS + 8, WOODS + 16, WOODS + 20], 2):
        data["T" + str(j)] = stamp(b * B)
    for k, v in data.items():
        page = page.replace("__" + k + "__", str(v))
    (OUT / "Canopy.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    start = time.monotonic()
    piece, versions = arrange()
    sf.write(OUT / "Canopy.wav", piece, SR, subtype="PCM_24")
    print("Printing the spectrogram and packing the player", flush=True)
    main = print_score(piece, versions)
    player(piece, versions, main)
    print(f"Canopy at {BPM} BPM. Rendered in {time.monotonic() - start:.1f} seconds.")
