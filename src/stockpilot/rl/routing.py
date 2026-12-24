"""G-CAST routing. Entropy is only used after determining the supervision role."""

import math
import random
from dataclasses import dataclass
from statistics import fmean

K = 8


def p90(values):
    ordered = sorted(values)
    if not ordered or any(not math.isfinite(v) or v < 0 for v in ordered):
        raise ValueError("Invalid full-vocabulary entropy")
    position = 0.9 * (len(ordered) - 1)
    low = int(position)
    return ordered[low] + (position - low) * (ordered[math.ceil(position)] - ordered[low])


def trimmed_mean(scores):
    values = sorted(v for v in scores if math.isfinite(v) and 0 <= v <= 1)
    if not values:
        return None
    trim = len(values) // 20
    return fmean(values[trim : len(values) - trim])


@dataclass
class Evidence:
    scores: list[float]
    entropy: list[list[float]]
    target: bool

    def uncertainty(self):
        if (
            len(self.scores) != K
            or len(self.entropy) != K
            or any(not math.isfinite(v) or not 0 <= v <= 1 for v in self.scores)
        ):
            raise ValueError("Unreliable reward group")
        return max(map(p90, self.entropy))


def route(groups: dict[str, Evidence], mode, seed, sft_budget, rl_budget):
    rng = random.Random(seed)
    # Entropy availability and target verification must not shift the reward reference.
    threshold = trimmed_mean(v for group in groups.values() for v in group.scores)
    pools = {"sft": [], "rl": [], "monitor": [], "quarantine": []}
    uncertainty = {}
    for key, group in groups.items():
        try:
            uncertainty[key] = group.uncertainty()
        except ValueError:
            pools["quarantine"].append(key)
    for key in uncertainty:
        group = groups[key]
        if max(group.scores) < threshold:
            role = "sft" if group.target else "quarantine"
        elif min(group.scores) >= threshold:
            role = "monitor"
        else:
            role = "rl"
        pools[role].append(key)

    if mode == "random":
        # Remove BOTH routing and ranking, keeping the same candidate universe and ceilings.
        keys = [key for key in uncertainty if key not in pools["quarantine"]]
        rng.shuffle(keys)
        pools["sft"] = [key for key in keys if groups[key].target][:sft_budget]
        pools["rl"] = [key for key in keys if key not in pools["sft"]]
        pools["monitor"] = []
    else:
        for role in ("sft", "rl"):
            rng.shuffle(pools[role])
            if mode == "entropy":
                pools[role].sort(key=uncertainty.get, reverse=True)
    return {
        "threshold": threshold,
        "uncertainty": uncertainty,
        "pools": pools,
        "sft": pools["sft"][:sft_budget],
        "rl": pools["rl"][:rl_budget],
    }


def filter_updates(scores, local, unreliable):
    """Keep complete on-policy groups only. A constant outcome can still have local credit."""
    if not len(scores) == len(local) == len(unreliable) or len(scores) % K:
        raise ValueError("Misaligned GRPO group")
    keep, dropped = [], {}
    for start in range(0, len(scores), K):
        indices = range(start, start + K)
        rewards = scores[start : start + K]
        if any(unreliable[i] or not 0 <= scores[i] <= 1 for i in indices):
            dropped[start] = "reward_error"
        elif min(rewards) == max(rewards) and not any(x for i in indices for _, _, x in local[i]):
            dropped[start] = "no_signal"
        else:
            keep.extend(indices)
    return keep, dropped
