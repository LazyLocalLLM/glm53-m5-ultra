"""Recalculate the published holdout statistics from public per-task records."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median


def exact_mcnemar(wins, losses):
    discordant = wins + losses
    lower_tail = sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1))
    return min(1.0, 2 * lower_tail / 2**discordant)


def binomial_cdf_root(n, k, target):
    """Invert P[X <= k] for the one-sided Clopper-Pearson limits."""
    coefficients = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                    for i in range(k + 1)]
    low, high = 0.0, 1.0
    for _ in range(55):
        p = (low + high) / 2
        if p in (0, 1):
            break
        cdf = sum(math.exp(c + i * math.log(p) + (n - i) * math.log1p(-p))
                  for i, c in enumerate(coefficients))
        if cdf > target:
            low = p
        else:
            high = p
    return (low + high) / 2


def report_pairs(rows, reference, label):
    gains = sum(r['finalist_pass'] == '1' and r[reference + '_pass'] == '0' for r in rows)
    losses = sum(r['finalist_pass'] == '0' and r[reference + '_pass'] == '1' for r in rows)
    n = len(rows)
    lower_gain = binomial_cdf_root(n, gains - 1, 0.975) if gains else 0.0
    upper_loss = binomial_cdf_root(n, losses, 0.025) if losses < n else 1.0
    print(f"{label}: {gains} wins, {losses} losses, difference {100*(gains-losses)/n:+.2f} pp, "
          f"two-sided exact McNemar p={exact_mcnemar(gains, losses):.3f}, "
          f"conservative one-sided 95% lower bound {100*(lower_gain-upper_loss):+.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?",
                        default=Path(__file__).parent / "evidence/paired-tasks.csv")
    args = parser.parse_args()
    with args.csv.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 968 or len({r["task"] for r in rows}) != len(rows):
        raise ValueError("Expected 968 distinct tasks")
    for arm in ("stock", "native", "finalist"):
        if arm == "native" and "native_pass" not in rows[0]:
            continue
        if any(r[arm + "_pass"] not in {"0", "1"} for r in rows):
            raise ValueError(f"Invalid pass/fail grade for {arm}")
        correct = sum(int(r[arm + "_pass"]) for r in rows)
        wall = sum(float(r[arm + "_wall_s"]) for r in rows)
        rates = [float(r[arm + "_decode_tps"]) for r in rows if r[arm + "_decode_tps"]]
        print(f"{arm}: {correct}/{len(rows)}, {100*correct/len(rows):.2f}%, "
              f"{correct*3600/wall:.1f} correct/hour, {wall/60:.2f} min, "
              f"{median(rates):.2f} median tok/s across {len(rates)} timed prompts")
    overlap = [r for r in rows if r["stock_decode_tps"] and r["finalist_decode_tps"]]
    stock = [float(r["stock_decode_tps"]) for r in overlap]
    finalist = [float(r["finalist_decode_tps"]) for r in overlap]
    print(f"Jointly timed: {len(overlap)}, stock {median(stock):.2f} tok/s, "
          f"finalist {median(finalist):.2f} tok/s, "
          f"median paired speedup {median(f/s for f,s in zip(finalist,stock)):.4f}x")
    report_pairs(rows, "stock", "Finalist vs stock")
    if "native_pass" in rows[0]:
        report_pairs(rows, "native", "Finalist vs native")
    suites = sorted({r['task'].split(':')[0] for r in rows})
    for suite in suites:
        report_pairs([r for r in rows if r['task'].split(':')[0] == suite], "stock", suite)


if __name__ == "__main__":
    main()
