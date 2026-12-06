import numpy as np
import csv
import sys
from river import drift
from river.drift.event_benchmark import collect_alarms, score_events
from benchmarks.drift_scenario_demo import mixture, references, stream, scenarios

def interval_scores(ref, alarms, tol=120):
    first, false, redundant = {}, 0, 0
    for a in sorted(alarms):
        hit = [o for o , c in zip(ref["onset"], ref["completion"]) if o <= a <= c+tol]
        if not hit:
            false += 1
        elif hit[0] in first:
            redundant += 1
        else:
            first[hit[0]] = a - hit[0]
    d = list(first.values())
    return len(d), len(ref["onset"]) - len(d), false, redundant, np.mean(d) if d else None

def spread_stream(seed, width, centres):
    rng = np.random.default_rng(seed)
    p = mixture(width, centres)
    return rng.normal(size=p.size) * (1 + (rng.random(p.size) < p))

def runs(seeds):
    for name, width, centres in scenarios():
        makes = {"mean" if centres else "none": stream}
        if name in ("single", "recurring"):
            makes["spread"] = spread_stream
        for change, make in makes.items():
            for seed in seeds:
                yield name, width, seed, change, make(seed, width, centres), references(centres, width)

class LevelSpread:
    def __init__(self, gap=300):
        self.level, self.spread = drift.ADWIN(), drift.ADWIN()
        self.gap, self.quiet, self.sources = gap, 0, []

    def update(self, x):
        self.level.update(x)
        self.spread.update((x- self.level.estimation) ** 2)
        hit = self.level.drift_detected or self.spread.drift_detected
        self.quiet -= 1
        self.drift_detected = hit and self.quiet <= 0
        if self.drift_detected:
            self.quiet = self.gap
            self.sources.append("level" if self.level.drift_detected else "spread")

def main():
    detectors = {
        "ADWIN": drift.ADWIN,
        "KSWIN": lambda: drift.KSWIN(seed=42),
        "PageHinkley": drift.PageHinkley,
        "LevelSpread": LevelSpread,
    }

    writer = csv.writer(sys.stdout, lineterminator = "\n")
    writer.writerow([
        "scenario", "width", "seed", "change", "detector",
        "tolerance", "matched", "missed",
        "false_alarms", "redundant", "mean_delay", "point_matched", "alarms", "sources"
    ])

    for *key, x, ref in runs(range(5,10)):
        for det, factory in detectors.items():
            d = factory()
            alarms = collect_alarms(d, x)
            point = score_events(ref["centre"], alarms, 120)["matched"]
            writer.writerow([*key, det, 120, *interval_scores(ref, alarms), point, alarms, getattr(d, "sources", "")])

if __name__ == "__main__":
    main()