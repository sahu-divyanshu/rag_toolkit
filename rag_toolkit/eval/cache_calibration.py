"""
The calibration experiment from Section 7: seed the cache with every
`seed` query, then fire every `paraphrase` and `near_miss` at it, at a
range of thresholds, and measure hit rate + accuracy at each one.
"""
from ..retrieval.semantic_cache import SemanticCache
from .cache_seed_data import SEED_GROUPS


async def calibrate(thresholds: list[float]) -> list[dict]:
    results = []
    for threshold in thresholds:
        cache = SemanticCache(threshold=threshold)
        for group in SEED_GROUPS:
            await cache.put(group["seed"], f"[cached answer for: {group['seed']}]")

        total_lookups = 0
        total_hits = 0
        correct_hits = 0   # paraphrase correctly matched its own seed
        incorrect_hits = 0  # near_miss incorrectly matched a seed (false positive / "trap")

        for group in SEED_GROUPS:
            total_lookups += 1
            hit = await cache.get(group["paraphrase"])
            if hit is not None:
                total_hits += 1
                if group["seed"] in hit[0]:
                    correct_hits += 1

            total_lookups += 1
            hit = await cache.get(group["near_miss"])
            if hit is not None:
                total_hits += 1
                if group["seed"] in hit[0]:
                    incorrect_hits += 1

        hit_rate = total_hits / total_lookups if total_lookups else 0.0
        accuracy = correct_hits / total_hits if total_hits else 0.0

        results.append({
            "threshold": threshold,
            "hit_rate": round(hit_rate, 3),
            "accuracy": round(accuracy, 3),
            "correct_hits": correct_hits,
            "incorrect_hits": incorrect_hits,
            "total_hits": total_hits,
        })
    return results
