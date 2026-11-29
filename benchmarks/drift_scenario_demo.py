import numpy as np
import csv
import sys
from river import drift
from river.drift.event_benchmark import collect_alarms, score_events

def mixture(width, centres):
    t = np.arange(6000)
    p = np.zeros(6000)
    for j,c in enumerate(centres):
        p += (-1) ** j * np.clip((t - c + width // 2 + 1) / width, 0, 1)
    return p

def stream(seed, width, centres):
    rng = np.random.default_rng(seed)
    p = mixture(width, centres)
    return rng.normal(size=p.size) + 2 * (rng.random(p.size) < p)

def scenarios():
    yield 'stationary', 0, []
    for w in (1,100,500):
        yield "single", w, [3000]
        yield "recurring", w, [1500, 3000, 4500]
    yield "frequent", 100, [1000, 2000, 3000, 4000, 5000]

def references(centres, width):
    onset = [c- width//2 for c in centres]
    return {"onset": onset, "centre": centres, 
    "completion": [o + width - 1 for o in onset]}


def main():
    detectors = {
        "ADWIN": drift.ADWIN,
        "KSWIN": lambda: drift.KSWIN(seed=42),
        "PageHinkley": drift.PageHinkley,
    }

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "scenario", "width", "seed", "reference", "detector",
        "tolerance", "matched", "missed",
        "false_alarms", "mean_delay", "hits", "alarms"
    ])

    for name, width, centres in scenarios():
        for seed in range(5):
            x = stream(seed, width, centres)
            for det, factory in detectors.items():
                alarms = collect_alarms(factory(), x)

                for ref, cps in references(centres, width).items():
                    for tol in (30, 120):
                        r = score_events(cps, alarms, tol)
                        hits = sum(1 << cps.index(c) for c, _ in r['matches'])
                        writer.writerow([name, width, seed, ref, det, tol,
                        r["matched"], r["missed"], r["false_alarms"],
                        r["mean_delay"], hits, alarms])


if __name__ == "__main__":
    main()