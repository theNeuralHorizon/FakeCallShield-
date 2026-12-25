"""
build_clips.py
Turns recordings into the 3-second clips the detector is trained and tested on.

    python ml/build_clips.py manifest.csv out/

manifest.csv has a header and one row per recording (16 kHz mono WAV):
    path,label,collection,family,split
      label       0 = person, 1 = synthetic voice
      collection  one recording setup or one synthetic voice
      family      things that must be held out together (a TTS engine, a language)
      split       dev or test

Every recording gives two clips: one as recorded, one degraded with a random mix
of room echo, tone change, background noise and a phone-like channel. Both classes
go through the same steps, so the damage itself says nothing about the label.
Volume is random too, because the app does not normalize it.
"""

import csv
import os
import random
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

RATE = 16000
LENGTH = 3 * RATE


def room_echo(x, r, n):
    size = int(r.uniform(0.08, 0.5) * RATE)
    tail = n.standard_normal(size) * np.exp(-6.9 * np.arange(size) / size)
    tail *= r.uniform(0.05, 0.6) / np.sqrt((tail ** 2).sum())
    tail[0] = 1
    return fftconvolve(x, tail)[:len(x)]


def tone_change(x, r):
    spectrum = np.fft.rfft(x)
    points = [r.uniform(-6, 6) for _ in range(6)]
    db = np.interp(np.linspace(0, 1, len(spectrum)), np.linspace(0, 1, 6), points)
    return np.fft.irfft(spectrum * 10 ** (db / 20), len(x))


def background_noise(x, r, n):
    snr, slope = r.uniform(12, 50), r.uniform(0, 1.2)
    spectrum = np.fft.rfft(n.standard_normal(len(x)))
    noise = np.fft.irfft(spectrum / (np.arange(len(spectrum)) + 20) ** slope, len(x))
    return x + noise / np.std(noise) * np.std(x) * 10 ** (-snr / 20)


def channel(x, r):
    kind = r.choice(["mulaw", "narrowband", "lowpass", "none", "none"])
    if kind == "none":
        return x
    if kind == "lowpass":
        return sosfilt(butter(4, r.uniform(4500, 7600), "lowpass", fs=RATE, output="sos"), x)
    band = [r.uniform(100, 300), r.uniform(3300, 3700)]
    y = resample_poly(sosfilt(butter(4, band, "bandpass", fs=RATE, output="sos"), x), 1, 2)
    if kind == "mulaw":
        peak = np.abs(y).max() + 1e-9
        code = np.sign(y) * np.log1p(255 * np.abs(y) / peak) / np.log(256)
        code = np.round(code * 127) / 127
        y = np.sign(code) * (256 ** np.abs(code) - 1) / 255 * peak
    return resample_poly(y, 2, 1)[:len(x)]


def degrade(x, r, n):
    if r.random() < 0.5:
        x = room_echo(x, r, n)
    if r.random() < 0.6:
        x = tone_change(x, r)
    if r.random() < 0.8:
        x = background_noise(x, r, n)
    return channel(x, r)


def main(manifest, out):
    os.makedirs(out, exist_ok=True)
    r, n = random.Random(0), np.random.default_rng(0)
    skipped = 0
    with open(manifest, newline="", encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    with open(os.path.join(out, "clips.f32"), "wb") as audio, \
         open(os.path.join(out, "clips.csv"), "w", newline="", encoding="utf8") as index:
        writer = csv.writer(index)
        writer.writerow(["path", "label", "collection", "family", "split", "variant"])
        for row in rows:
            x, rate = sf.read(row["path"], dtype="float64", always_2d=True)
            x = x[:, 0]
            if rate != RATE or len(x) < LENGTH or np.std(x) < 1e-4:
                skipped += 1
                continue
            for variant in ("clean", "degraded"):
                middle = (len(x) - LENGTH) // 2
                start = middle if variant == "clean" or row["split"] == "test" else r.randint(0, len(x) - LENGTH)
                y = x[start:start + LENGTH]
                if np.std(y) < 1e-4:
                    continue
                if variant == "degraded":
                    y = degrade(y, r, n)
                y = y / np.abs(y).max() * 10 ** r.uniform(-1.6, -0.02)
                audio.write((np.round(y * 32767) / 32768).astype("<f4").tobytes())
                writer.writerow([row["path"], row["label"], row["collection"], row["family"], row["split"], variant])
    print(f"{len(rows) - skipped} recordings used, {skipped} skipped (wrong rate, too short or silent)")


if __name__ == "__main__":
    main(*sys.argv[1:3])
