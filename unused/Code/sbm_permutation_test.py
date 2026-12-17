"""Fixed-graph, class-size and gender-preserving ID permutation test for a Bernoulli SBM.

From unused/ run python3 -m Code.sbm_permutation_test --shuffles 10 --seed 20261008
Uses only the standard library; leaves the input graph unchanged.
"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "validation"
GRAPH = ROOT / "results" / "part-1" / "contact_graph.graphml"
METADATA = ROOT / "data" / "highschool_2012_metadata.txt"
NS = {"g": "http://graphml.graphdrawing.org/xmlns"}


def read_graph(path):
    root = ET.parse(path).getroot()
    graph = root.find("g:graph", NS)
    if graph is None or graph.get("edgedefault") != "undirected":
        raise ValueError("Expected an undirected GraphML graph")
    keys = {key.get("attr.name"): key.get("id")
            for key in root.findall("g:key", NS) if key.get("for") == "node"}
    class_key = keys["class"]
    labels_by_id = {}
    for node in graph.findall("g:node", NS):
        node_id = int(node.get("id"))
        data = {entry.get("key"): entry.text for entry in node.findall("g:data", NS)}
        if node_id in labels_by_id or not data.get(class_key):
            raise ValueError("Duplicate vertex or missing class label")
        labels_by_id[node_id] = data[class_key]
    vertices = tuple(sorted(labels_by_id))
    index = {node_id: i for i, node_id in enumerate(vertices)}
    edges = []
    for edge in graph.findall("g:edge", NS):
        if edge.get("directed") in ("true", "1"):
            raise ValueError("Unexpected directed edge")
        i, j = sorted((index[int(edge.get("source"))], index[int(edge.get("target"))]))
        if i == j:
            raise ValueError("Unexpected self-loop")
        edges.append((i, j))
    if len(set(edges)) != len(edges):
        raise ValueError("Unexpected parallel edges")
    return vertices, tuple(labels_by_id[i] for i in vertices), tuple(sorted(edges))


def read_genders(path, vertices, labels):
    """Read gender by student ID and check metadata against graph classes."""
    metadata = {}
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f"Expected ID, class, gender on metadata line {line_number}")
            node_id, group, gender = fields
            node_id = int(node_id)
            if node_id in metadata:
                raise ValueError(f"Duplicate metadata ID: {node_id}")
            metadata[node_id] = (group, gender)
    genders = []
    for node_id, group in zip(vertices, labels):
        if node_id not in metadata:
            raise ValueError(f"Missing gender metadata for ID {node_id}")
        metadata_group, gender = metadata[node_id]
        if metadata_group != group:
            raise ValueError(f"Class mismatch between graph and metadata for ID {node_id}")
        genders.append(gender)
    return tuple(genders)


def fit_sbm(labels, edges):
    """Refit every block probability and return the maximized log-likelihood."""
    sizes = Counter(labels)
    groups = sorted(sizes)
    counts = Counter(tuple(sorted((labels[i], labels[j]))) for i, j in edges)
    blocks = []
    terms = []
    for r_index, r in enumerate(groups):
        for s in groups[r_index:]:
            possible = math.comb(sizes[r], 2) if r == s else sizes[r] * sizes[s]
            count = counts[r, s]
            nonedges = possible - count
            if not 0 <= count <= possible:
                raise ValueError("Invalid edge count for group pair")
            probability = count / possible if possible else None
            # The limiting convention 0*log(0)=0 handles empty/full blocks.
            contribution = 0.0
            if count:
                contribution += count * math.log(probability)
            if nonedges:
                contribution += nonedges * math.log1p(-probability)
            terms.append(contribution)
            blocks.append((r, s, count, possible, probability, contribution))
    assert sum(row[2] for row in blocks) == len(edges)
    assert sum(row[3] for row in blocks) == math.comb(len(labels), 2)
    return math.fsum(terms), blocks


def write_csv(path, header, rows):
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def shuffle_ids(vertices, genders, shuffles, seed):
    """Map each original ID to a random ID of the same gender.

    Class and gender attributes stay attached to the destination IDs. Replacing
    edge endpoint IDs with this mapping preserves every class/gender count.
    When genders is None, all IDs belong to one unrestricted pool.
    """
    if len(set(vertices)) != len(vertices):
        raise ValueError("Vertex IDs must be unique")
    if genders is None:
        genders = ("all",) * len(vertices)
    if len(genders) != len(vertices):
        raise ValueError("One gender is required for every vertex")
    pools = [[i for i, value in enumerate(genders) if value == gender]
             for gender in sorted(set(genders))]
    rng = random.Random(seed)
    for shuffle in range(1, shuffles + 1):
        permuted_ids = list(vertices)
        for positions in pools:
            ids = [vertices[i] for i in positions]
            rng.shuffle(ids)
            for position, node_id in zip(positions, ids):
                permuted_ids[position] = node_id
        yield shuffle, tuple(permuted_ids)


def shuffle_fits(original_labels, edges, shuffles, seed, genders=None):
    """Refit SBM assignments from ID permutations, optionally within gender.

    Evaluating original edges with each destination ID's class is equivalent
    to relabeling edge endpoints while leaving class memberships fixed.
    """
    original_sizes = Counter(original_labels)
    original_counts = Counter(zip(original_labels, genders)) if genders is not None else None
    for shuffle, indices in shuffle_ids(tuple(range(len(original_labels))), genders, shuffles, seed):
        labels = tuple(original_labels[i] for i in indices)
        assert Counter(labels) == original_sizes
        if genders is not None:
            assert Counter(zip(labels, genders)) == original_counts
        score, fit = fit_sbm(labels, edges)
        yield shuffle, labels, score, fit


def monte_carlo_p(observed, scores):
    """Inclusive upper tail: tied shuffled scores count as exceedances."""
    if not scores:
        raise ValueError("At least one shuffled score is required")
    exceedances = sum(score >= observed for score in scores)
    return exceedances, (1 + exceedances) / (len(scores) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shuffles", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261008)
    args = parser.parse_args()
    if args.shuffles < 1:
        parser.error("--shuffles must be positive")

    OUT.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(GRAPH.read_bytes()).hexdigest()
    vertices, original_labels, edges = read_graph(GRAPH)
    genders = read_genders(METADATA, vertices, original_labels)
    original_sizes = Counter(original_labels)
    original_gender_counts = Counter(zip(original_labels, genders))
    id_assignments = [vertices] + [ids for _, ids in shuffle_ids(vertices, genders, args.shuffles, args.seed)]
    observed, observed_fit = fit_sbm(original_labels, edges)
    scores = []
    fit_rows = [(0, "observed", *block) for block in observed_fit]
    assignments = [original_labels]
    for shuffle, labels, score, fit in shuffle_fits(original_labels, edges, args.shuffles, args.seed, genders):
        scores.append(score)
        fit_rows.extend((shuffle, "shuffled", *block) for block in fit)
        assignments.append(tuple(labels))

    exceedances, p_value = monte_carlo_p(observed, scores)
    assert hashlib.sha256(GRAPH.read_bytes()).hexdigest() == source_hash
    result = {
        "score": "Maximized Bernoulli SBM log-likelihood conditional on fixed labels",
        "logarithm": "natural (nats)",
        "larger_scores_mean": "Better fit of the observed graph under the fitted SBM",
        "graph_file": GRAPH.name,
        "graph_sha256": source_hash,
        "vertices": len(vertices),
        "edges": len(edges),
        "group_sizes": dict(sorted(original_sizes.items())),
        "gender_counts_per_class": {
            group: {gender: original_gender_counts[group, gender] for gender in sorted(set(genders))}
            for group in sorted(original_sizes)
        },
        "gender_metadata_file": METADATA.name,
        "shuffles": args.shuffles,
        "seed": args.seed,
        "rng": "Python random.Random (Mersenne Twister), shuffle fresh ID pools within gender each iteration",
        "python_version": platform.python_version(),
        "vertex_order": "Ascending integer vertex ID",
        "sampling": "Uniform ID permutations within gender, with replacement across iterations; class sizes and gender counts preserved",
        "id_mapping": "Each original ID maps to a destination ID of the same gender; destination classes stay fixed",
        "refitting": "All symmetric block probabilities refitted separately for every assignment",
        "possible_pairs": "n_r*n_s for r<s; n_r*(n_r-1)/2 for r=s",
        "observed_score": observed,
        "shuffled_scores": scores,
        "shuffled_mean": statistics.mean(scores),
        "shuffled_min": min(scores),
        "shuffled_max": max(scores),
        "shuffled_at_least_observed": exceedances,
        "monte_carlo_formula": "(1 + count(shuffled_score >= observed_score))/(B + 1)",
        "monte_carlo_numerator": 1 + exceedances,
        "monte_carlo_denominator": args.shuffles + 1,
        "monte_carlo_p": p_value,
        "minimum_attainable_p": 1 / (args.shuffles + 1),
        "checks": {
            "group_sizes_preserved_in_all_shuffles": True,
            "gender_counts_per_class_preserved_in_all_shuffles": True,
            "graph_unchanged": True,
            "block_counts_reconcile_with_graph": True,
        },
    }
    write_csv(OUT / "sbm_permutation_scores.csv",
              ["shuffle", "assignment", "log_likelihood_nats", "at_least_observed"],
              [(0, "observed", observed, "")] +
              [(i, "shuffled", score, score >= observed) for i, score in enumerate(scores, 1)])
    write_csv(OUT / "sbm_permutation_fits.csv",
              ["shuffle", "assignment", "class1", "class2", "edges", "possible_edges", "p_hat", "log_likelihood_contribution"],
              fit_rows)
    write_csv(OUT / "sbm_permutation_labels.csv",
              ["id", "observed"] + [f"shuffle_{i}" for i in range(1, args.shuffles + 1)],
              [(node_id, *(labels[i] for labels in assignments)) for i, node_id in enumerate(vertices)])
    write_csv(OUT / "sbm_permutation_ids.csv",
              ["id", "class", "gender", "observed_id"] +
              [f"shuffle_{i}" for i in range(1, args.shuffles + 1)],
              [(node_id, original_labels[i], genders[i], *(ids[i] for ids in id_assignments))
               for i, node_id in enumerate(vertices)])
    (OUT / "sbm_permutation_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
