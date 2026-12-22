"""Оконная оценка ЧДД по базовому импедансу, частота в циклах/мин."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

FS = 10
WINDOW, STEP = 60, 10
LOW, HIGH = 0.1, 0.6
ROOT = Path(__file__).resolve().parent


def read_record(path):
    with path.open(encoding="utf-8-sig") as src:
        names = next(csv.reader(src))
        cols = [names.index(c) for c in ("TIME_s", "BASE_1_Ω")]
        t, x = np.loadtxt(src, delimiter=",", usecols=cols, unpack=True)
    if len(t) < WINDOW * 200 or not np.isfinite(x).all() or not np.allclose(np.diff(t), .005, atol=1e-7, rtol=0):
        raise ValueError("Нужна конечная равномерная запись 200 Гц длительностью от 60 с")
    return t, x


def prepare(x):
    down = signal.resample_poly(x - np.median(x), 1, 20, padtype="line")
    sos = signal.butter(3, [LOW, HIGH], btype="bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, down)


def estimate(y):
    # Один порог на окно, пропорциональный его робастному размаху.
    span = np.percentile(y, 90) - np.percentile(y, 10)
    peaks = signal.find_peaks(y, distance=int(np.ceil(FS / HIGH)), prominence=max(.25 * span, 1e-9))[0]
    intervals = np.diff(peaks) / FS
    good = intervals[(intervals >= 1 / HIGH) & (intervals <= 1 / LOW)]
    rate = 60 / np.median(good) if len(good) >= 3 else np.nan
    f, p = signal.periodogram(y, fs=FS, window="hann", detrend="linear")
    band = (f >= LOW) & (f <= HIGH)
    fb, power = f[band], p[band]
    k = np.argmax(power)
    spectral = 60 * fb[k] if power.sum() > 1e-16 else np.nan
    concentration = power[max(0, k-1):k+2].sum() / power.sum() if power.sum() else 0
    accepted = bool(np.isfinite(rate) and abs(rate-spectral) <= 2 and concentration >= .45
                    and good.size >= .8 * max(1, intervals.size) and span >= .02)
    return rate, spectral, concentration, span, len(good), accepted, peaks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT.parent / "2024-10-10 15-58-01 018 rcms.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t, x = read_record(args.csv)
    y = prepare(x)
    base = x[::20]
    local_span = ndimage.maximum_filter1d(base, 60) - ndimage.minimum_filter1d(base, 60)
    limits = np.flatnonzero(np.diff(np.r_[False, local_span < .09, False])).reshape(-1, 2)
    quiet = [(left / FS + t[0], right / FS + t[0]) for left, right in limits if right-left >= 7*FS]
    with (args.out / "low_amplitude.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["start_s", "end_s"])
        writer.writerows(quiet)
    rows = []
    for i in range(0, len(y)-WINDOW*FS+1, STEP*FS):
        start = t[0] + i / FS
        rate, spectral, concentration, span, count, consistent, _ = estimate(y[i:i+WINDOW*FS])
        overlaps = any(left < start + WINDOW and right > start for left, right in quiet)
        rows.append((start, start+WINDOW/2, rate, spectral, concentration, span, count,
                     consistent and not overlaps, overlaps))
    with (args.out / "windows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow("start_s center_s peak_bpm spectral_bpm concentration span_ohm valid_intervals accepted low_amplitude".split())
        writer.writerows(rows)
    a = np.array(rows)
    ok = a[:, 7].astype(bool)
    fig, ax = plt.subplots(figsize=(10, 3.4), layout="constrained")
    ax.plot(a[:,1]/60, a[:,3], color="#ac6525", alpha=.75, lw=1, label="Спектр")
    ax.scatter(a[~ok,1]/60, a[~ok,2], s=10, color="#a8acb2", label="Пики, окно отклонено")
    ax.scatter(a[ok,1]/60, a[ok,2], s=10, color="#00675e", label="Пики, окно принято")
    ax.set(xlabel="Время от начала записи, мин", ylabel="ЧДД, цикл/мин")
    ax.legend(ncols=3, fontsize=8); ax.grid(alpha=.2)
    fig.savefig(args.out/"trend.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9,4), sharex=True, layout="constrained")
    s = min(180, (len(y)-WINDOW*FS)//FS)
    axes[0].plot(t[s*200:(s+60)*200:10], x[s*200:(s+60)*200:10], color="#344873")
    axes[0].set_ylabel("BASE 1, Ом")
    z = y[s*FS:(s+60)*FS]
    if len(z) == WINDOW*FS:
        times = t[0] + s + np.arange(len(z))/FS
        peaks = estimate(z)[-1]
        axes[1].plot(times,z,color="#00675e"); axes[1].scatter(times[peaks],z[peaks],color="#b35725",s=18)
    axes[1].set(xlabel="Время, с", ylabel="После фильтра, Ом")
    fig.savefig(args.out/"example.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
    for ax, (lo, hi) in zip(axes, [(220, 320), (440, 530)]):
        take = (t >= lo) & (t <= hi)
        ax.plot(t[take][::20], x[take][::20], lw=1, color="#344873")
        for left, right in quiet:
            if lo <= left < hi:
                ax.axvspan(left, right, color="#e2a04b", alpha=.35)
        ax.set(xlabel="Время, с", ylabel="BASE 1, Ом")
    fig.savefig(args.out/"pauses.png", dpi=180); plt.close(fig)
    print(f"Отсчётов: {len(t)}. Время: {t[0]}…{t[-1]} с. Принято окон: {ok.sum()}/{len(a)}.")
    if ok.any():
        print("Квартили ЧДД:", np.percentile(a[ok,2],[25,50,75]).round(2))
    print("Таблица и графики:", args.out)


if __name__ == "__main__":
    main()
