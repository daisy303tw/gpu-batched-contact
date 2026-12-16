# time to 50/90/95% (training log, 25-iteration trailing mean) from the GPU compute time per iteration
# (collection + learning), iterations above 3x the run's median replaced by the median.
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for d in sys.argv[1:]:
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    g = lambda t: np.array([e.value for e in ea.Scalars(t)])
    s, c, l = g("Metrics/success_rate"), g("Perf/collection_time"), g("Perf/learning_time")
    n = min(len(s), len(c), len(l)); s, it = s[:n], (c + l)[:n] if len(c) == len(l) else (c[:n] + l[:n])
    med = np.median(it); it = np.where(it > 3 * med, med, it); cum = np.cumsum(it) / 60
    m = np.array([s[max(0, i - 24):i + 1].mean() for i in range(n)])
    out = []
    for th in (0.5, 0.9, 0.95):
        k = np.argmax(m >= th) if (m >= th).any() else None
        out.append(f"{int(th*100)}%: it {k} {cum[k]:.1f} min" if k is not None else f"{int(th*100)}%: not reached")
    print(d.split("/")[-1], f"n={n} median it {med:.2f}s last25 {m[-1]:.3f} |", " | ".join(out))
