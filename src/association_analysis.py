import pandas as pd
from itertools import combinations, chain
from pathlib import Path
import numpy as np

# =========================
# FP-tree Node Definition
# =========================


class FPTreeNode:
    def __init__(self, item, count, parent):
        self.item = item
        self.count = count
        self.parent = parent
        self.children = {}
        self.link = None

    def increment(self, count):
        self.count += count

# =========================
# FP-tree Construction
# =========================


def build_fp_tree(transactions, min_support):
    # Count item frequencies
    item_counts = {}
    for transaction in transactions:
        for item in transaction:
            item_counts[item] = item_counts.get(item, 0) + 1

    # Keep only frequent items
    item_counts = {
        item: count
        for item, count in item_counts.items()
        if count >= min_support
    }

    if not item_counts:
        return None, None

    # Header table: item -> [support, first_node]
    header_table = {item: [count, None] for item, count in item_counts.items()}

    # Sort items by descending support
    sorted_items = sorted(item_counts.items(), key=lambda x: (-x[1], x[0]))
    order = {item: i for i, (item, _) in enumerate(sorted_items)}

    # Create root
    root = FPTreeNode("null", 0, None)

    # Build the tree
    for transaction in transactions:
        filtered = [item for item in transaction if item in item_counts]
        filtered.sort(key=lambda item: order[item])

        current = root
        for item in filtered:
            if item in current.children:
                current.children[item].increment(1)
            else:
                new_node = FPTreeNode(item, 1, current)
                current.children[item] = new_node

                # Update header table links
                if header_table[item][1] is None:
                    header_table[item][1] = new_node
                else:
                    link = header_table[item][1]
                    while link.link is not None:
                        link = link.link
                    link.link = new_node

            current = current.children[item]

    return root, header_table

# =========================
# Conditional Pattern Base
# =========================


def extract_conditional_pattern_base(item, header_table):
    patterns = []
    node = header_table[item][1]

    while node is not None:
        path = []
        parent = node.parent
        while parent is not None and parent.item != "null":
            path.append(parent.item)
            parent = parent.parent

        if path:
            patterns.append((path[::-1], node.count))

        node = node.link

    return patterns

# =========================
# FP-Growth Recursion
# =========================


def fp_growth(header_table, min_support, prefix, frequent_itemsets):
    # increasing support
    items = sorted(header_table.items(), key=lambda x: x[1][0])

    for item, (support, _) in items:
        new_itemset = prefix | {item}
        frequent_itemsets.append(new_itemset)

        conditional_patterns = extract_conditional_pattern_base(
            item, header_table)
        conditional_transactions = []
        for path, count in conditional_patterns:
            for _ in range(count):
                conditional_transactions.append(set(path))

        tree, new_header = build_fp_tree(conditional_transactions, min_support)
        if new_header is not None:
            fp_growth(new_header, min_support, new_itemset, frequent_itemsets)

# =========================
# 4.1 Frequent Itemsets
# =========================


def find_frequent_itemsets(dataset: pd.DataFrame, min_support_count: int) -> list[set[str]]:
    transactions = []
    for _, row in dataset.iterrows():
        transaction = set(dataset.columns[row == 1])
        transactions.append(transaction)

    _, header_table = build_fp_tree(transactions, min_support_count)

    frequent_itemsets = []
    if header_table is not None:
        fp_growth(header_table, min_support_count, set(), frequent_itemsets)

    return frequent_itemsets

# =========================
# Helper: powerset
# =========================


def powerset(s):
    return chain.from_iterable(combinations(s, r) for r in range(1, len(s)))

# =========================
# Helper: compute supports
# =========================


def compute_supports(frequent_itemsets, df):
    supports = {}
    transactions = df.values
    columns = df.columns

    for itemset in frequent_itemsets:
        mask = np.ones(len(df), dtype=bool)
        for item in itemset:
            col_idx = columns.get_loc(item)
            mask = mask & (transactions[:, col_idx] == 1)
        supports[frozenset(itemset)] = mask.sum()
    return supports

# =========================
# 4.2 Rule Generation (اصلاح شده)
# =========================


def generate_rules(frequent_itemsets: list[set[str]], df: pd.DataFrame, min_confidence: float) -> list[tuple[set[str], set[str]]]:
    rules = []
    support_dict = compute_supports(frequent_itemsets, df)

    for itemset in frequent_itemsets:
        if len(itemset) < 2:
            continue

        for antecedent in powerset(itemset):
            antecedent = set(antecedent)
            consequent = itemset - antecedent
            if not consequent:
                continue
            confidence = support_dict[frozenset(
                itemset)] / support_dict[frozenset(antecedent)]
            if confidence >= min_confidence:
                rules.append((antecedent, consequent))

    return rules

# =========================
# 4.3 Run Analysis & Save
# =========================


def main():
    DATA_PATH = "../dist/adult_preprocessed.csv"
    OUTPUT_DIR = Path("../dist")
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    min_support = 13000
    min_confidence = 0.95

    frequent_itemsets = find_frequent_itemsets(df, min_support)
    rules = generate_rules(frequent_itemsets, df, min_confidence)

    # save frequent itemsets
    with open(OUTPUT_DIR / "freq_itemsets.txt", "w") as f:
        for itemset in frequent_itemsets:
            f.write(", ".join(sorted(itemset)) + "\n")

    # save rules
    with open(OUTPUT_DIR / "rules.txt", "w") as f:
        for antecedent, consequent in rules:
            left = ", ".join(sorted(antecedent))
            right = ", ".join(sorted(consequent))
            f.write(f"({left}) -> ({right})\n")

    print("Number of frequent itemsets:", len(frequent_itemsets))
    print("Number of rules:", len(rules))


if __name__ == "__main__":
    main()
