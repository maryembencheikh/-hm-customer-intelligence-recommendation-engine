"""Generate the synthetic dataset served by the public demo API.

Everything here is invented and generated from a fixed seed: customer and
article identifiers, product names and attributes, recommendation scores and
sources. No input file is read, so no H&M / Kaggle data, model or artifact can
end up in the demo. The output has the same schema as the real recommendation
parts, plus a fictitious product catalog.

Output (default: $HM_RECO_DEMO_DIR, else <project root>/demo_data):
    recommendations/part-00000.parquet  customer_id, rank, article_id, score, from_* flags
    articles.parquet                    article_id, product_name, category, colour, price
    manifest.json                       seed, counts, "synthetic": true

Run: python -m hm_reco.demo.generate [--output DIR]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import duckdb

from hm_reco.data.sources import sql_literal

SEED = 20261210
N_CUSTOMERS = 500
N_ARTICLES = 400
N_RECOMMENDATIONS = 12
CUSTOMER_PREFIX = "DEMO-C"
ARTICLE_PREFIX = "DEMO-A"

# Invented catalog vocabulary: category -> (price range in EUR, styles).
CATEGORIES = {
    "T-shirt": ((7.99, 24.99), ["Organic cotton", "Relaxed", "Striped", "Boxy", "Graphic"]),
    "Shirt": ((19.99, 49.99), ["Linen", "Oxford", "Poplin", "Flannel", "Denim"]),
    "Sweater": ((24.99, 69.99), ["Ribbed", "Cable-knit", "Merino", "Oversized", "Cropped"]),
    "Hoodie": ((24.99, 54.99), ["Zip-up", "Heavyweight", "Fleece", "Relaxed", "Washed"]),
    "Jeans": ((29.99, 69.99), ["Wide-leg", "Slim", "Straight", "Bootcut", "Barrel"]),
    "Trousers": ((24.99, 59.99), ["Pleated", "Cargo", "Tailored", "Drawstring", "Cropped"]),
    "Dress": ((24.99, 89.99), ["Wrap", "Slip", "Midi", "Shirt", "Knitted"]),
    "Skirt": ((19.99, 54.99), ["Pleated", "A-line", "Denim", "Satin", "Mini"]),
    "Jacket": ((39.99, 119.99), ["Bomber", "Quilted", "Utility", "Cropped", "Faux-leather"]),
    "Coat": ((59.99, 159.99), ["Wool-blend", "Trench", "Puffer", "Double-breasted", "Teddy"]),
    "Sneakers": ((29.99, 89.99), ["Canvas", "Chunky", "Retro", "Low-top", "Knit"]),
    "Boots": ((49.99, 129.99), ["Chelsea", "Lug-sole", "Ankle", "Lace-up", "Western"]),
    "Bag": ((14.99, 59.99), ["Tote", "Crossbody", "Shoulder", "Mini", "Canvas"]),
    "Scarf": ((9.99, 29.99), ["Wool", "Checked", "Chunky-knit", "Silky", "Fringed"]),
}
COLOURS = ["Black", "White", "Navy", "Beige", "Grey", "Olive", "Burgundy", "Sky blue",
           "Cream", "Brown", "Sage", "Rust", "Pink", "Charcoal"]
# Share of each primary source, close to the engine's candidate quotas.
SOURCE_WEIGHTS = {"from_popularity": 0.65, "from_itemcf": 0.15, "from_repurchase": 0.15, "from_spc": 0.05}
# The three profiles shown in the UI (customer number -> source weights).
PROFILE_SOURCE_WEIGHTS = {
    1: {"from_popularity": 0.35, "from_itemcf": 0.25, "from_repurchase": 0.30, "from_spc": 0.10},  # regular
    2: {"from_popularity": 0.75, "from_itemcf": 0.20, "from_repurchase": 0.05, "from_spc": 0.00},  # occasional
    3: {"from_popularity": 1.00, "from_itemcf": 0.00, "from_repurchase": 0.00, "from_spc": 0.00},  # cold start
}


def make_articles(rng: random.Random) -> list[tuple]:
    rows = []
    categories = list(CATEGORIES)
    for i in range(1, N_ARTICLES + 1):
        category = categories[(i - 1) % len(categories)]
        (low, high), styles = CATEGORIES[category]
        style = rng.choice(styles)
        colour = rng.choice(COLOURS)
        price = round(rng.uniform(low, high) * 2) / 2 - 0.01  # x.49 / x.99 style
        rows.append((f"{ARTICLE_PREFIX}{i:04d}", f"{style} {category.lower()}", category, colour, max(price, 4.99)))
    return rows


def make_recommendations(rng: random.Random, article_ids: list[str]) -> list[tuple]:
    rows = []
    sources = list(SOURCE_WEIGHTS)
    for c in range(1, N_CUSTOMERS + 1):
        customer_id = f"{CUSTOMER_PREFIX}{c:04d}"
        weights = list(PROFILE_SOURCE_WEIGHTS.get(c, SOURCE_WEIGHTS).values())
        possible = [src for src, w in zip(sources, weights) if w > 0]
        picked = rng.sample(article_ids, N_RECOMMENDATIONS)
        scores = sorted((round(rng.gauss(0.6, 0.8), 6) for _ in picked), reverse=True)
        for rank, (article_id, score) in enumerate(zip(picked, scores), start=1):
            flags = dict.fromkeys(sources, 0.0)
            flags[rng.choices(sources, weights)[0]] = 1.0
            if len(possible) > 1 and rng.random() < 0.12:  # some articles come from two sources
                flags[rng.choice(possible)] = 1.0
            rows.append((customer_id, rank, article_id, score, *flags.values()))
    return rows


def generate(output: Path) -> dict:
    rng = random.Random(SEED)
    articles = make_articles(rng)
    recommendations = make_recommendations(rng, [a[0] for a in articles])

    (output / "recommendations").mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("CREATE TABLE articles (article_id VARCHAR, product_name VARCHAR, category VARCHAR, "
                "colour VARCHAR, price DOUBLE)")
    con.executemany("INSERT INTO articles VALUES (?, ?, ?, ?, ?)", articles)
    con.execute("CREATE TABLE recommendations (customer_id VARCHAR, rank INTEGER, article_id VARCHAR, "
                "score DOUBLE, from_popularity DOUBLE, from_itemcf DOUBLE, from_repurchase DOUBLE, "
                "from_spc DOUBLE)")
    con.executemany("INSERT INTO recommendations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", recommendations)
    con.execute(f"COPY (SELECT * FROM articles ORDER BY article_id) TO "
                f"{sql_literal(output / 'articles.parquet')} (FORMAT PARQUET)")
    con.execute(f"COPY (SELECT * FROM recommendations ORDER BY customer_id, rank) TO "
                f"{sql_literal(output / 'recommendations' / 'part-00000.parquet')} (FORMAT PARQUET)")
    con.close()

    manifest = {"synthetic": True, "seed": SEED, "customers": N_CUSTOMERS, "articles": N_ARTICLES,
                "recommendations": len(recommendations),
                "note": "Invented data, independent of the H&M Kaggle dataset."}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    from hm_reco.api.app import demo_dir

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(generate(args.output or demo_dir()), indent=2))


if __name__ == "__main__":
    main()
