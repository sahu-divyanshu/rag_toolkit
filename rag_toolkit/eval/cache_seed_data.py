"""
Section 7's calibration prototype, scaled down from the notes' 500 queries
to a runnable demo size (raise SEED_GROUPS and re-run against a real key if
you want a statistically meaningful sweep - the harness in
cache_calibration.py doesn't care how many groups you give it).

Each group: (seed, paraphrase, near_miss).
- seed: the "already cached" query.
- paraphrase: different words, SAME intent - a cache hit here is correct.
- near_miss: superficially similar but a DIFFERENT question - a cache hit
  here is the "trap" the calibration is trying to catch.
"""

SEED_GROUPS = [
    {
        "seed": "Explain the ending of the movie Arrival",
        "paraphrase": "Please clarify the conclusion of the movie Arrival",
        "near_miss": "Who directed the movie Arrival",
    },
    {
        "seed": "How do I reset my password",
        "paraphrase": "What are the steps to recover my account access",
        "near_miss": "What are the password complexity requirements",
    },
    {
        "seed": "What was Q1 2026 revenue",
        "paraphrase": "Can you tell me the revenue figure for the first quarter of 2026",
        "near_miss": "What was Q4 2025 revenue",
    },
    {
        "seed": "Why is my data pipeline running slowly",
        "paraphrase": "What could cause reduced throughput in my pipeline",
        "near_miss": "How do I set up a new data pipeline",
    },
    {
        "seed": "What does error code 1099-MISC mean",
        "paraphrase": "Can you explain what error 1099-MISC indicates",
        "near_miss": "How do I report an error to support",
    },
    {
        "seed": "How many vacation days do I accrue per month",
        "paraphrase": "What is the monthly paid time off accrual rate",
        "near_miss": "How do I request vacation days",
    },
    {
        "seed": "What happens during a consumer group rebalance",
        "paraphrase": "Can you describe the internals of partition rebalancing",
        "near_miss": "How do I trigger a manual rebalance",
    },
    {
        "seed": "How long is a password recovery link valid",
        "paraphrase": "What is the expiration time on account recovery links",
        "near_miss": "How do I disable password recovery links",
    },
    {
        "seed": "What drove revenue growth in Q1 2026",
        "paraphrase": "Which segment contributed most to the Q1 2026 growth",
        "near_miss": "What is the revenue forecast for Q2 2026",
    },
    {
        "seed": "Can unused vacation days carry over to next year",
        "paraphrase": "Is there a carryover policy for unused paid time off",
        "near_miss": "Can I sell back unused vacation days",
    },
]
