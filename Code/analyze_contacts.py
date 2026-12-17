"""Audit the supplied contact data and construct the common simple graph.

Run with Python 3.9+; uses only the standard library. Source files are read-only.
The official data dictionary defines a row timestamp as the END of [t-20, t].
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from zoneinfo import ZoneInfo
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1] / "data"
OUT = ROOT.parent / "runs" / "part-1"
STEP = 20
UNKNOWN = "Unknown"

def read_rows(path, fields):
    rows = []
    blank_lines = 0
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            blank_lines += 1
            continue
        row = tuple(part.strip() for part in line.split("\t"))
        if len(row) != fields:
            raise ValueError(f"{path.name}:{line_no}: expected {fields} fields")
        rows.append(row)
    return rows, blank_lines


def quantile(values, p):
    """Linear interpolation at zero-based index (n-1)*p (type 7)."""
    values = sorted(values)
    pos = (len(values) - 1) * p
    low, high = math.floor(pos), math.ceil(pos)
    return values[low] + (pos - low) * (values[high] - values[low])


def describe(values):
    return {
        "n": len(values), "min": min(values), "q1": quantile(values, .25),
        "median": quantile(values, .5), "q3": quantile(values, .75),
        "p90": quantile(values, .9), "p95": quantile(values, .95),
        "p99": quantile(values, .99), "max": max(values),
        "mean": mean(values), "population_sd": pstdev(values),
        "sum": sum(values),
    }


def save_csv(name, header, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    raw, blank_contacts = read_rows(ROOT / "thiers_2012.csv", 5)
    meta, blank_metadata = read_rows(ROOT / "highschool_2012_metadata.txt", 3)
    labels, gender = {}, {}
    duplicate_meta_ids = 0
    for person, group, sex in meta:
        person = int(person)
        if person in labels:
            duplicate_meta_ids += 1
            if (labels[person], gender[person]) != (group or UNKNOWN, sex):
                raise ValueError(f"Conflicting metadata for ID {person}")
        labels[person], gender[person] = group or UNKNOWN, sex

    records = [(int(t), int(i), int(j), gi, gj) for t, i, j, gi, gj in raw]
    contact_ids = {i for _, i, _, _, _ in records} | {j for _, _, j, _, _ in records}
    vertices = sorted(set(labels) | contact_ids)
    missing_label_ids = [i for i in vertices if labels.get(i, UNKNOWN) == UNKNOWN]
    mismatches = [(t, i, gi, labels[i]) for t, i, j, gi, gj in records
                  if i in labels and labels[i] != UNKNOWN and labels[i] != gi]
    mismatches += [(t, j, gj, labels[j]) for t, i, j, gi, gj in records
                   if j in labels and labels[j] != UNKNOWN and labels[j] != gj]
    if mismatches:
        raise ValueError(f"Contact/metadata class mismatches: {mismatches[:5]}")
    for i in vertices:
        labels.setdefault(i, UNKNOWN)
        gender.setdefault(i, "")

    # A pair at a different timestamp is a new recorded interval. A repeated
    # unordered pair at the SAME timestamp is a duplicate, including reversals.
    interval_keys = {(t, min(i, j), max(i, j)) for t, i, j, _, _ in records}
    kept = sorted((t, i, j) for t, i, j in interval_keys if i != j)
    weights = Counter((i, j) for t, i, j in kept)
    neighbors = {i: set() for i in vertices}
    strengths = Counter({i: 0 for i in vertices})
    active_times = defaultdict(set)
    for (i, j), w in weights.items():
        neighbors[i].add(j)
        neighbors[j].add(i)
        strengths[i] += STEP * w
        strengths[j] += STEP * w
    for t, i, j in kept:
        active_times[i].add(t)
        active_times[j].add(t)

    groups = sorted(set(labels.values()))
    group_sizes = Counter(labels.values())
    group_edges = Counter(tuple(sorted((labels[i], labels[j]))) for i, j in weights)
    density_rows = []
    for a_index, a in enumerate(groups):
        for b in groups[a_index:]:
            possible = math.comb(group_sizes[a], 2) if a == b else group_sizes[a] * group_sizes[b]
            count = group_edges[a, b]
            density_rows.append((a, b, count, possible, count / possible if possible else None))

    timestamps = sorted({t for t, _, _ in kept})
    paris = ZoneInfo("Europe/Paris")
    dates = defaultdict(list)
    for t, i, j in kept:
        dates[datetime.fromtimestamp(t, paris).date().isoformat()].append((t, i, j))
    degrees = [len(neighbors[i]) for i in vertices]
    edge_seconds = [STEP * w for w in weights.values()]
    person_seconds = [strengths[i] for i in vertices]
    within_edges = sum(n for (a, b), n in group_edges.items() if a == b)
    within_intervals = sum(w for (i, j), w in weights.items() if labels[i] == labels[j])
    degree_bins = [(f"{lo}–{lo+9}", sum(lo <= k < lo + 10 for k in degrees))
                   for lo in range(0, max(degrees) + 1, 10)]
    time_bin_bounds = [(20, 60), (60, 300), (300, 1200), (1200, 3600), (3600, 7200), (7200, None)]
    edge_time_bins = [
        {"lower_seconds_inclusive": lo, "upper_seconds_exclusive": hi,
         "count": sum(s >= lo and (hi is None or s < hi) for s in edge_seconds)}
        for lo, hi in time_bin_bounds
    ]

    # Independent identities provide meaningful graph and time reconciliations.
    assert sum(degrees) == 2 * len(weights)
    assert sum(weights.values()) == len(kept)
    assert sum(person_seconds) == 2 * sum(edge_seconds)
    assert sum(group_sizes.values()) == len(vertices)
    assert sum(row[2] for row in density_rows) == len(weights)
    assert sum(count for _, count in degree_bins) == len(vertices)
    assert sum(row["count"] for row in edge_time_bins) == len(weights)

    summary = {
        "sources": {name: {"sha256": hashlib.sha256((ROOT/name).read_bytes()).hexdigest()}
                    for name in ("thiers_2012.csv", "highschool_2012_metadata.txt")},
        "data_dictionary": "https://sociopatterns.org/datasets/high-school-dynamic-contact-networks/",
        "policy": {
            "period": "All supplied timestamps, no temporal filtering; each row covers [t-20,t].",
            "vertices": "Union of metadata IDs and contact IDs; retain metadata-only IDs as isolates.",
            "labels": "Metadata class is the group label; retain missing labels as Unknown. No imputation.",
            "repeats": "Count distinct timestamps for each unordered non-self pair; one graph edge iff count > 0.",
            "duplicates": "Deduplicate on (timestamp,min(id1,id2),max(id1,id2)).",
            "loops": "Exclude self-contact rows from edge/time analysis.",
            "time_units": "Seconds; pair time=20*w; person pair-time=sum of incident pair times.",
            "simultaneous_contacts": "Person pair-time counts simultaneous partners separately.",
            "quantiles": "Type 7 linear interpolation, zero-based index (n-1)*p.",
        },
        "audit": {
            "raw_contact_rows": len(raw), "metadata_rows": len(meta),
            "blank_contact_lines": blank_contacts, "blank_metadata_lines": blank_metadata,
            "contact_ids": len(contact_ids), "metadata_ids": len(set(int(r[0]) for r in meta)),
            "contact_only_ids": sorted(contact_ids - {int(r[0]) for r in meta}),
            "metadata_only_ids": sorted({int(r[0]) for r in meta} - contact_ids),
            "missing_class_ids": missing_label_ids, "class_mismatch_count": len(mismatches),
            "missing_metadata_gender_count": sum(not r[2] for r in meta),
            "missing_contact_class_fields": sum(not g for r in records for g in r[3:]),
            "exact_duplicate_rows": len(raw) - len(set(raw)),
            "duplicate_interval_keys": len(records) - len(interval_keys),
            "loop_rows": sum(i == j for _, i, j, _, _ in records),
            "duplicate_metadata_ids": duplicate_meta_ids,
            "timestamps_are_multiples_of_20": all(t % STEP == 0 for t in timestamps),
            "timestamps_are_nondecreasing": all(a[0] <= b[0] for a, b in zip(records, records[1:])),
            "retained_interval_rows": len(kept),
        },
        "observation": {
            "timestamp_min": min(timestamps), "timestamp_max": max(timestamps),
            "interval_start_utc": datetime.fromtimestamp(min(timestamps)-STEP, timezone.utc).isoformat(),
            "interval_end_utc": datetime.fromtimestamp(max(timestamps), timezone.utc).isoformat(),
            "interval_start_paris": datetime.fromtimestamp(min(timestamps)-STEP, paris).isoformat(),
            "interval_end_paris": datetime.fromtimestamp(max(timestamps), paris).isoformat(),
            "distinct_recorded_timestamps": len(timestamps),
            "daily_rows": {date: len(rows) for date, rows in sorted(dates.items())},
        },
        "graph": {"vertices": len(vertices), "edges": len(weights),
                  "density": len(weights)/math.comb(len(vertices),2),
                  "isolates": [i for i in vertices if not neighbors[i]],
                  "groups": dict(sorted(group_sizes.items())),
                  "within_group_edges": within_edges, "between_group_edges": len(weights)-within_edges,
                  "within_group_intervals": within_intervals,
                  "between_group_intervals": len(kept)-within_intervals},
        "degrees": describe(degrees), "edge_weights_intervals": describe(list(weights.values())),
        "edge_total_contact_seconds": describe(edge_seconds),
        "vertex_total_pair_contact_seconds": describe(person_seconds),
        "degree_bins": degree_bins, "edge_time_bins": edge_time_bins,
        "group_density_upper_triangle": density_rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    save_csv("vertices.csv", ["id", "class", "gender", "degree", "total_pair_contact_seconds", "seconds_with_any_contact"],
             [(i, labels[i], gender[i], len(neighbors[i]), strengths[i], STEP*len(active_times[i])) for i in vertices])
    save_csv("edges.csv", ["id1", "id2", "w_intervals", "total_contact_seconds"],
             [(i, j, w, STEP*w) for (i,j), w in sorted(weights.items())])
    save_csv("group_densities.csv", ["class1", "class2", "edges", "possible_edges", "density"], density_rows)
    distributions = []
    for metric, unit, values in [("degree", "neighbors", degrees),
                                 ("edge_total_contact_time", "seconds", edge_seconds),
                                 ("vertex_total_pair_contact_time", "seconds", person_seconds)]:
        counts = Counter(values)
        cumulative = 0
        support = range(max(values)+1) if metric == "degree" else sorted(counts)
        for value in support:
            count = counts[value]
            cumulative += count
            distributions.append((metric, unit, value, count, count/len(values), cumulative/len(values)))
    save_csv("distributions.csv", ["metric", "unit", "value", "count", "proportion", "cumulative_proportion"], distributions)

    namespace = "http://graphml.graphdrawing.org/xmlns"
    ET.register_namespace("", namespace)
    tag = lambda name: f"{{{namespace}}}{name}"
    graphml = ET.Element(tag("graphml"))
    for key, scope, kind in [("class", "node", "string"), ("degree", "node", "int"),
                              ("total_pair_contact_seconds", "node", "int"),
                              ("w_intervals", "edge", "int"), ("total_contact_seconds", "edge", "int")]:
        ET.SubElement(graphml, tag("key"), {"id": key, "for": scope, "attr.name": key, "attr.type": kind})
    graph = ET.SubElement(graphml, tag("graph"), {"id": "G", "edgedefault": "undirected"})
    for i in vertices:
        node = ET.SubElement(graph, tag("node"), {"id": str(i)})
        for key, value in [("class", labels[i]), ("degree", len(neighbors[i])), ("total_pair_contact_seconds", strengths[i])]:
            ET.SubElement(node, tag("data"), {"key": key}).text = str(value)
    for index, ((i,j), w) in enumerate(sorted(weights.items())):
        edge = ET.SubElement(graph, tag("edge"), {"id": f"e{index}", "source": str(i), "target": str(j)})
        ET.SubElement(edge, tag("data"), {"key": "w_intervals"}).text = str(w)
        ET.SubElement(edge, tag("data"), {"key": "total_contact_seconds"}).text = str(STEP*w)
    ET.indent(graphml)
    ET.ElementTree(graphml).write(OUT / "contact_graph.graphml", encoding="utf-8", xml_declaration=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
