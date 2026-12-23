"""Сравнение методов и проверка устойчивости выводов по windows.csv."""
from pathlib import Path
import csv
import numpy as np
from analyze import plt

folder = Path(__file__).resolve().parent / "output"
with (folder / "windows.csv").open() as file:
    rows = list(csv.DictReader(file))
time = np.array([float(r["center_s"]) / 60 for r in rows])
peak = np.array([float(r["peak_bpm"]) for r in rows])
spectrum = np.array([float(r["spectral_bpm"]) for r in rows])
accepted = np.array([r["accepted"] == "True" for r in rows])
quiet = np.array([r["low_amplitude"] == "True" for r in rows])
delta = np.abs(peak - spectrum)
both = np.isfinite(delta)
for name, mask in [("Все пары", both), ("С ослаблением", both & quiet),
                   ("Без ослабления", both & ~quiet), ("Принятые", accepted)]:
    print(name, mask.sum(), np.percentile(delta[mask], [50, 90]), (delta[mask] > 2).sum())

with (folder / "sensitivity.csv").open("w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["mode", "count", "median", "min10_20", "min50_60"])
    for name, mask in [("baseline", accepted), ("strict", accepted & (delta <= 1)),
                       ("nonoverlap", accepted & (np.arange(len(rows)) % 6 == 0)),
                       ("all_available", np.isfinite(peak))]:
        values = [np.median(peak[mask & segment]) for segment in
                  [time >= 0, (time >= 10) & (time < 20), (time >= 50) & (time < 60)]]
        writer.writerow([name, mask.sum(), *np.round(values, 2)])
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
for mask, color, label in [(both & ~quiet, "#00675e", "Без ослабления"),
                           (both & quiet, "#b35725", "С ослаблением")]:
    ax.scatter(peak[mask], spectrum[mask], s=22, alpha=.65, color=color, label=label)
ax.plot([6, 22], [6, 22], "--", color="#435268", label="Равенство оценок")
ax.set(xlabel="По межпиковым интервалам, цикл/мин", ylabel="По спектру, цикл/мин")
ax.legend()
ax.grid(alpha=.15)
fig.savefig(folder / "agreement.png", dpi=180)
