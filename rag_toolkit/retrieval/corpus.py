"""
A small, hand-built corpus deliberately designed so every technique in
Sections 4-6 has something real to demonstrate against:
- doc 1: semantic-friendly (password reset / account recovery - no shared
  words with a natural query, needs dense search)
- doc 2: keyword-friendly (a specific error code - needs exact match, BM25)
- doc 3: metadata-filter target (tagged with a specific quarter/department)
- doc 4: jargon-heavy (needs HyDE - a short casual query like "why is my
  pipeline slow" is vocabulary-distant from this doc's actual wording)
- docs 5-8: filler/distractor documents so retrieval has to do real work
  instead of matching against a corpus of size 4
"""

DOCUMENTS = [
    {
        "id": "doc1",
        "text": (
            "Account Recovery Steps. If you have lost access to your account, navigate to the "
            "sign-in page and select 'Forgot your credentials'. You will receive a recovery link "
            "at your registered email address. Follow the link to set a new secret phrase for your "
            "account. Recovery links expire after 30 minutes for security reasons."
        ),
        "metadata": {"tags": ["support", "account"], "date": "2025-11-01"},
    },
    {
        "id": "doc2",
        "text": (
            "Error Code Reference. Error 1099-MISC indicates a mismatch between the reported "
            "withholding amount and the amount on file. This typically occurs when a vendor "
            "record was updated after the original form was generated. Regenerate the form after "
            "confirming the vendor's current tax details."
        ),
        "metadata": {"tags": ["support", "finance", "errors"], "date": "2025-09-15"},
    },
    {
        "id": "doc3",
        "text": (
            "Quarterly Revenue Summary. Total revenue for the first quarter of 2026 was 42.3 "
            "million dollars, an increase of 11 percent over the same quarter last year. Growth "
            "was primarily driven by the enterprise segment, which grew 18 percent year over year."
        ),
        "metadata": {"tags": ["finance", "revenue"], "date": "2026-04-02", "quarter": "Q1-2026"},
    },
    {
        "id": "doc4",
        "text": (
            "Throughput Degradation Diagnostics. Sustained reductions in per-worker message "
            "processing rate are frequently attributable to head-of-line blocking in the consumer "
            "group's partition assignment, particularly under skewed key distributions. Rebalancing "
            "partition counts relative to consumer parallelism is the standard first remediation."
        ),
        "metadata": {"tags": ["engineering", "performance"], "date": "2025-12-10"},
    },
    {
        "id": "doc5",
        "text": (
            "Vacation Policy Overview. Full-time employees accrue 1.5 days of paid time off per "
            "month of continuous employment. Unused time off carries over up to a maximum of 10 "
            "days into the following calendar year."
        ),
        "metadata": {"tags": ["hr", "policy"], "date": "2025-06-01"},
    },
    {
        "id": "doc6",
        "text": (
            "Quarterly Revenue Summary. Total revenue for the fourth quarter of 2025 was 38.1 "
            "million dollars. This is the quarter immediately preceding the Q1 2026 report."
        ),
        "metadata": {"tags": ["finance", "revenue"], "date": "2026-01-05", "quarter": "Q4-2025"},
    },
    {
        "id": "doc7",
        "text": (
            "Password Complexity Requirements. Secret phrases must be at least 12 characters and "
            "include a mix of letter case, numerals, and symbols. Reusing any of the last 5 secret "
            "phrases is not permitted."
        ),
        "metadata": {"tags": ["support", "account"], "date": "2025-08-20"},
    },
    {
        "id": "doc8",
        "text": (
            "Consumer Group Rebalancing Internals. When partition ownership shifts during a "
            "rebalance, in-flight offsets committed by the previous owner may be briefly "
            "reprocessed by the new owner, which is expected and does not indicate data loss."
        ),
        "metadata": {"tags": ["engineering", "performance"], "date": "2025-12-18"},
    },
]
