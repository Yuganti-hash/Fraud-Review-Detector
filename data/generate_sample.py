"""
generate_sample.py
------------------
Generates a synthetic reviews.csv (10,000 rows) for testing the EDA notebook
without needing the real Kaggle Amazon Reviews dataset.

Usage:
    python data/generate_sample.py
"""

import random
import string
import csv
import os
import time

random.seed(42)

# ---------------------------------------------------------------------------
# Word pools for fake / genuine review text
# ---------------------------------------------------------------------------
FRAUD_WORDS = [
    "amazing", "perfect", "love", "great", "excellent", "fantastic",
    "best", "awesome", "highly recommend", "five stars", "buy this",
    "must have", "incredible", "superb", "outstanding", "wonderful",
    "exceptional", "top quality", "value for money", "satisfied",
]

GENUINE_WORDS = [
    "good", "okay", "decent", "not bad", "works fine", "as expected",
    "broke after", "returned", "disappointed", "quality could be better",
    "shipping was slow", "average", "nothing special", "would not buy again",
    "fits well", "sturdy", "lightweight", "easy to use", "battery life",
    "customer service", "packaging", "arrived damaged", "exactly as described",
]

PRODUCT_IDS = [f"B{random.randint(10000000,99999999)}" for _ in range(200)]
REVIEWER_PREFIX = "REVIEWER"

SUMMARIES_FRAUD = [
    "Great product!", "Love it!", "Perfect!", "Highly recommended!",
    "Amazing buy!", "Excellent!", "Five stars!", "Must buy!", "Superb!",
]
SUMMARIES_GENUINE = [
    "Works as expected", "Decent product", "Could be better",
    "Average quality", "Broke after a week", "Not worth the price",
    "Shipping was slow", "Good value", "As described",
]


def random_text(word_pool: list, min_words: int = 20, max_words: int = 120) -> str:
    n = random.randint(min_words, max_words)
    return " ".join(random.choices(word_pool, k=n))


def generate_reviews(n: int = 10_000) -> list[dict]:
    rows = []
    base_time = int(time.time()) - 5 * 365 * 24 * 3600  # ~5 years ago

    for i in range(n):
        # ~30 % fraud  (unverified) to create a realistic class imbalance
        is_fraud = random.random() < 0.30
        verified = not is_fraud

        if is_fraud:
            review_text = random_text(FRAUD_WORDS, 15, 80)
            summary = random.choice(SUMMARIES_FRAUD)
            # Fraud reviews cluster heavily at 5 stars
            rating = random.choices([1, 2, 3, 4, 5], weights=[1, 1, 5, 15, 78])[0]
        else:
            review_text = random_text(GENUINE_WORDS, 20, 150)
            summary = random.choice(SUMMARIES_GENUINE)
            # Genuine reviews follow a more natural J-shaped distribution
            rating = random.choices([1, 2, 3, 4, 5], weights=[10, 8, 12, 20, 50])[0]

        reviewer_id = f"{REVIEWER_PREFIX}{random.randint(100000, 999999)}"
        asin = random.choice(PRODUCT_IDS)
        unix_time = base_time + random.randint(0, 5 * 365 * 24 * 3600)

        rows.append(
            {
                "reviewText": review_text,
                "overall": rating,
                "verified": verified,
                "summary": summary,
                "reviewerID": reviewer_id,
                "asin": asin,
                "unixReviewTime": unix_time,
            }
        )

    return rows


def main():
    # Resolve output path relative to this script's location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "reviews.csv")

    print("[*] Generating 10,000 synthetic reviews...")
    rows = generate_reviews(10_000)

    fieldnames = [
        "reviewText", "overall", "verified",
        "summary", "reviewerID", "asin", "unixReviewTime",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f'[OK] Saved {len(rows):,} rows -> {output_path}')
    fraud_count = sum(1 for r in rows if not r["verified"])
    genuine_count = len(rows) - fraud_count
    print(f'   Fraud (unverified) : {fraud_count:,}  ({fraud_count/len(rows)*100:.1f} %)')
    print(f'   Genuine (verified) : {genuine_count:,}  ({genuine_count/len(rows)*100:.1f} %)')


if __name__ == "__main__":
    main()
