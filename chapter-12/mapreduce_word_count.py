"""
Chapter 12: MapReduce word count (Fig. 12.1)

Simulates each MapReduce stage in plain Python:
- Input splits, map, shuffle and sort, reduce, final counts
- Optional: the same word count in PySpark, if it is installed
"""

import os
import sys

SPLITS = ["the cat sat", "the dog sat", "the cat ran"]

# Which reducer handles which words, as drawn in Fig. 12.1.
# Reducer 4 shows that one reducer can handle several keys.
REDUCERS = {1: ["the"], 2: ["cat"], 3: ["sat"], 4: ["dog", "ran"]}


def map_split(text):
    """Emit a (word, 1) pair for every word in one input split."""
    return [(word, 1) for word in text.split()]


def shuffle(mapped):
    """Group the 1s from all mappers by word."""
    # Groups stay in first-seen order to match the reducers in the figure.
    # A real framework sorts the keys within each reducer.
    groups = {}
    for pairs in mapped:
        for word, one in pairs:
            groups.setdefault(word, []).append(one)
    return groups


def simulate_mapreduce():
    """Run the word count and print every stage."""
    print("INPUT SPLITS")
    for i, text in enumerate(SPLITS, 1):
        print(f"  Split {i}: {text}")

    print("\nMAP")
    mapped = [map_split(text) for text in SPLITS]
    for i, pairs in enumerate(mapped, 1):
        print(f"  Mapper {i}: " + ", ".join(f"({word}, {one})" for word, one in pairs))

    print("\nSHUFFLE AND SORT")
    groups = shuffle(mapped)
    for word, ones in groups.items():
        print(f"  {word}: {ones}")

    print("\nREDUCE")
    counts = {}
    for reducer, words in REDUCERS.items():
        totals = {word: sum(groups[word]) for word in words}
        counts.update(totals)
        print(f"  Reducer {reducer}: " + ", ".join(f"{w} {n}" for w, n in totals.items()))

    print("\nFINAL COUNTS")
    for word, count in counts.items():
        print(f"  {word} {count}")


def spark_word_count():
    """Run the same word count in PySpark (optional)."""
    print("\nPYSPARK VERSION (OPTIONAL)")
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        print("  PySpark is not installed; run pip install pyspark "
              "(Java required) to see the Spark version.")
        return

    # Make Spark's worker processes use the same Python as this script
    os.environ["PYSPARK_PYTHON"] = sys.executable

    spark = SparkSession.builder.master("local[*]").appName("WordCount").getOrCreate()
    counts = (
        spark.sparkContext.parallelize(SPLITS)
        .flatMap(lambda text: text.split())
        .map(lambda word: (word, 1))
        .reduceByKey(lambda a, b: a + b)
        .collect()
    )
    # Spark returns the words in no fixed order, so sort by count, then word
    for word, count in sorted(counts, key=lambda pair: (-pair[1], pair[0])):
        print(f"  {word} {count}")
    spark.stop()


if __name__ == "__main__":
    simulate_mapreduce()
    spark_word_count()
