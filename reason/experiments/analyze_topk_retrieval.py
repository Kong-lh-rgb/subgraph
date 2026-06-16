#!/usr/bin/env python3
"""Analyze top-K retrieval graph properties for READ-KG.

This is an offline diagnostic script. It does not call the Reader and does not
modify the stable reproduction path. Given a retrieval_result_*.pth file, it
reports answer/gold recall, topic-answer connectivity, graph compactness, rank
statistics, and optional Graphviz DOT/PNG samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
from tqdm import tqdm

REASON_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REASON_DIR not in sys.path:
    sys.path.insert(0, REASON_DIR)

from preprocess.evidence_organizer import score_candidate, strip_score  # noqa: E402


BOTTLENECK_ORDER = {
    "answer_entity_missing": 0,
    "gold_edge_missing": 1,
    "disconnected_evidence": 2,
    "partial_gold_evidence": 3,
    "noise_overload": 4,
    "gold_covered_compact": 5,
    "no_gold_annotation": 6,
}


def torch_load(path: str):
    try:
        import torch
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "PyTorch is required to load retrieval .pth files. "
            "Run this in the reasoner environment on the server."
        ) from exc
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def resolve_analysis_path(dataset: str, split: str, analysis_path: str | None = None) -> str | None:
    if analysis_path:
        return analysis_path
    analysis_dir = os.path.abspath(
        os.path.join(
            REASON_DIR,
            "..",
            "retrieve",
            "data_files",
            dataset,
            "question_analysis",
        )
    )
    candidates = [
        os.path.join(analysis_dir, f"{split}.hybrid_qwen_llama.jsonl"),
        os.path.join(analysis_dir, f"{split}.llama31_8b.jsonl"),
        os.path.join(analysis_dir, f"{split}.qwen35flash.jsonl"),
        os.path.join(analysis_dir, f"{split}.jsonl"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return None


def load_analysis_by_id(path: str | None) -> dict:
    if not path:
        return {}
    by_id = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = record.get("id")
            if sample_id:
                by_id[str(sample_id)] = record
    return by_id


def finite_mean(values: list[float]) -> float:
    clean = [float(value) for value in values if not is_nan(value)]
    return float(np.mean(clean)) if clean else math.nan


def finite_median(values: list[float]) -> float:
    clean = [float(value) for value in values if not is_nan(value)]
    return float(np.median(clean)) if clean else math.nan


def is_nan(value) -> bool:
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def safe_divide(num: float, den: float) -> float:
    return float(num) / float(den) if den else math.nan


def sample_scored_triples(sample: dict) -> list:
    return sample.get("scored_triples") or sample.get("scored_triplets") or sample.get("triples") or []


def unique_ranked_triples(scored_triples: list, k: int) -> tuple[list[tuple[str, str, str]], list[float]]:
    triples = []
    scores = []
    seen = set()
    for item in scored_triples:
        if len(item) < 3:
            continue
        triple = strip_score(item)
        if triple in seen:
            continue
        seen.add(triple)
        triples.append(triple)
        try:
            scores.append(float(item[3]) if len(item) >= 4 else math.nan)
        except (TypeError, ValueError):
            scores.append(math.nan)
        if len(triples) >= k:
            break
    return triples, scores


def normalize_gold_triples(sample: dict) -> list[tuple[str, str, str]]:
    output = []
    seen = set()
    for item in sample.get("target_relevant_triples", []) or []:
        if len(item) < 3:
            continue
        triple = tuple(item[:3])
        if triple in seen:
            continue
        seen.add(triple)
        output.append(triple)
    return output


def build_adjacency(triples: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, tuple[str, str, str]]]]:
    adjacency: dict[str, list[tuple[str, tuple[str, str, str]]]] = defaultdict(list)
    for triple in triples:
        head, _, tail = triple
        adjacency[head].append((tail, triple))
        adjacency[tail].append((head, triple))
    return adjacency


def graph_nodes(triples: list[tuple[str, str, str]]) -> set[str]:
    nodes = set()
    for head, _, tail in triples:
        nodes.add(head)
        nodes.add(tail)
    return nodes


def connected_components(adjacency: dict[str, list[tuple[str, tuple[str, str, str]]]]) -> list[set[str]]:
    remaining = set(adjacency)
    components = []
    while remaining:
        start = next(iter(remaining))
        queue = deque([start])
        seen = {start}
        remaining.remove(start)
        while queue:
            node = queue.popleft()
            for nxt, _ in adjacency.get(node, []):
                if nxt in seen:
                    continue
                seen.add(nxt)
                remaining.discard(nxt)
                queue.append(nxt)
        components.append(seen)
    components.sort(key=len, reverse=True)
    return components


def shortest_topic_answer_path(
    adjacency: dict[str, list[tuple[str, tuple[str, str, str]]]],
    topic_entities: set[str],
    answer_entities: set[str],
    max_hops: int,
) -> tuple[float, list[tuple[str, str, str]]]:
    sources = [node for node in topic_entities if node in adjacency]
    targets = {node for node in answer_entities if node in adjacency}
    if not sources or not targets:
        return math.nan, []

    queue = deque(sources)
    parent: dict[str, tuple[str | None, tuple[str, str, str] | None]] = {
        source: (None, None) for source in sources
    }
    hit = None
    while queue:
        node = queue.popleft()
        depth = 0
        cur = node
        while parent[cur][0] is not None:
            depth += 1
            cur = parent[cur][0]
        if node in targets:
            hit = node
            break
        if depth >= max_hops:
            continue
        for nxt, edge in adjacency.get(node, []):
            if nxt in parent:
                continue
            parent[nxt] = (node, edge)
            queue.append(nxt)

    if hit is None:
        return math.nan, []

    path = []
    cur = hit
    while parent[cur][0] is not None:
        prev, edge = parent[cur]
        if edge is not None:
            path.append(edge)
        cur = prev
    path.reverse()
    return float(len(path)), path


def relation_tail(relation: str) -> str:
    parts = [part for part in str(relation).replace("/", ".").split(".") if part]
    return parts[-1] if parts else str(relation)


def compute_step_features(
    triples: list[tuple[str, str, str]],
    analysis: dict | None,
    threshold: float,
) -> dict:
    analysis = analysis or {}
    step_count = len(analysis.get("reasoning_steps", []) or [])
    if not triples:
        return {
            "reasoning_step_count": step_count,
            "covered_step_count": 0,
            "step_coverage": math.nan if step_count == 0 else 0.0,
            "mean_best_step_score": math.nan,
            "answer_anchor_edge_fraction": math.nan,
            "constraint_anchor_edge_fraction": math.nan,
            "topic_anchor_edge_fraction": math.nan,
        }

    features = [
        score_candidate(triple, idx, len(triples), analysis)
        for idx, triple in enumerate(triples)
    ]
    covered = {
        item.get("best_step_idx")
        for item in features
        if item.get("best_step_idx") is not None
        and item.get("best_step_score", 0.0) >= threshold
    }
    return {
        "reasoning_step_count": step_count,
        "covered_step_count": len(covered),
        "step_coverage": safe_divide(len(covered), step_count) if step_count else math.nan,
        "mean_best_step_score": finite_mean([item["best_step_score"] for item in features]),
        "answer_anchor_edge_fraction": finite_mean([
            1.0 if item["answer_anchor"] > 0 else 0.0 for item in features
        ]),
        "constraint_anchor_edge_fraction": finite_mean([
            1.0 if item["constraint_anchor"] > 0 else 0.0 for item in features
        ]),
        "topic_anchor_edge_fraction": finite_mean([
            1.0 if item["topic_anchor"] > 0 else 0.0 for item in features
        ]),
    }


def classify_bottleneck(
    answer_any: float,
    gold_hit_count: int,
    has_gold: bool,
    reachability: float,
    full_gold_covered: float,
    offpath_edge_ratio: float,
    offpath_node_ratio: float,
    noise_edge_threshold: float,
    noise_node_threshold: float,
) -> str:
    if not has_gold:
        return "no_gold_annotation"
    if answer_any == 0.0:
        return "answer_entity_missing"
    if gold_hit_count == 0:
        return "gold_edge_missing"
    if reachability == 0.0:
        return "disconnected_evidence"
    if full_gold_covered == 1.0 and (
        offpath_edge_ratio >= noise_edge_threshold
        or (not is_nan(offpath_node_ratio) and offpath_node_ratio >= noise_node_threshold)
    ):
        return "noise_overload"
    if full_gold_covered == 1.0:
        return "gold_covered_compact"
    return "partial_gold_evidence"


def compute_sample_metrics(
    sample_id: str,
    sample: dict,
    analysis: dict | None,
    k: int,
    step_threshold: float,
    max_hops: int,
    noise_edge_threshold: float,
    noise_node_threshold: float,
) -> tuple[dict, dict]:
    triples, scores = unique_ranked_triples(sample_scored_triples(sample), k)
    selected_set = set(triples)
    nodes = graph_nodes(triples)
    adjacency = build_adjacency(triples)
    components = connected_components(adjacency)

    gold_triples = normalize_gold_triples(sample)
    gold_set = set(gold_triples)
    gold_nodes = graph_nodes(gold_triples)
    topic_entities = set(sample.get("q_entity_in_graph", []) or [])
    answer_entities = set(sample.get("a_entity_in_graph", []) or [])

    gold_hit_count = len(gold_set & selected_set)
    has_gold = bool(gold_set)
    gold_triple_recall = safe_divide(gold_hit_count, len(gold_set)) if has_gold else math.nan
    full_gold_covered = 1.0 if has_gold and gold_hit_count == len(gold_set) else 0.0
    gold_node_recall = safe_divide(len(nodes & gold_nodes), len(gold_nodes)) if gold_nodes else math.nan

    answer_node_hits = len(nodes & answer_entities)
    answer_any = 1.0 if answer_node_hits > 0 else 0.0
    answer_fraction = safe_divide(answer_node_hits, len(answer_entities)) if answer_entities else math.nan
    topic_node_hits = len(nodes & topic_entities)
    topic_fraction = safe_divide(topic_node_hits, len(topic_entities)) if topic_entities else math.nan

    shortest_hops, shortest_path = shortest_topic_answer_path(
        adjacency,
        topic_entities,
        answer_entities,
        max_hops=max_hops,
    )
    reachability = 0.0 if is_nan(shortest_hops) else 1.0

    first_gold_rank = math.nan
    first_answer_rank = math.nan
    for rank, triple in enumerate(triples, start=1):
        if is_nan(first_gold_rank) and triple in gold_set:
            first_gold_rank = rank
        if is_nan(first_answer_rank) and (
            triple[0] in answer_entities or triple[2] in answer_entities
        ):
            first_answer_rank = rank

    offpath_edge_ratio = (
        1.0 - safe_divide(gold_hit_count, len(triples))
        if triples
        else math.nan
    )
    offpath_node_ratio = (
        safe_divide(len(nodes - gold_nodes), len(nodes))
        if nodes and gold_nodes
        else math.nan
    )

    relation_counter = Counter(relation_tail(relation) for _, relation, _ in triples)
    top_relation_count = max(relation_counter.values()) if relation_counter else 0
    relation_entropy = 0.0
    if relation_counter and triples:
        probs = np.array(list(relation_counter.values()), dtype=np.float64) / len(triples)
        relation_entropy = float(-(probs * np.log2(probs)).sum())

    largest_component_nodes = len(components[0]) if components else 0
    largest_component_edges = 0
    if components:
        largest = components[0]
        largest_component_edges = sum(1 for h, _, t in triples if h in largest and t in largest)

    row = {
        "sample_id": sample_id,
        "question": sample.get("question", ""),
        "K": k,
        "selected_edge_count": len(triples),
        "selected_node_count": len(nodes),
        "duplicate_removed_count": max(0, min(len(sample_scored_triples(sample)), k) - len(triples)),
        "topic_entity_count": len(topic_entities),
        "topic_entity_hit_count": topic_node_hits,
        "topic_entity_fraction_recall": topic_fraction,
        "answer_entity_count": len(answer_entities),
        "answer_entity_hit_count": answer_node_hits,
        "answer_entity_any_recall": answer_any,
        "answer_entity_fraction_recall": answer_fraction,
        "gold_edge_count": len(gold_set),
        "gold_edge_hit_count": gold_hit_count,
        "gold_triple_recall": gold_triple_recall,
        "full_gold_covered": full_gold_covered,
        "gold_node_count": len(gold_nodes),
        "gold_node_recall": gold_node_recall,
        "topic_to_answer_reachability": reachability,
        "shortest_topic_answer_hops": shortest_hops,
        "first_gold_rank": first_gold_rank,
        "first_answer_rank": first_answer_rank,
        "offpath_edge_ratio": offpath_edge_ratio,
        "offpath_node_ratio": offpath_node_ratio,
        "connected_component_count": len(components),
        "largest_component_node_count": largest_component_nodes,
        "largest_component_node_fraction": safe_divide(largest_component_nodes, len(nodes)) if nodes else math.nan,
        "largest_component_edge_count": largest_component_edges,
        "largest_component_edge_fraction": safe_divide(largest_component_edges, len(triples)) if triples else math.nan,
        "relation_unique_count": len(relation_counter),
        "top_relation_count": top_relation_count,
        "top_relation_fraction": safe_divide(top_relation_count, len(triples)) if triples else math.nan,
        "relation_entropy": relation_entropy,
        "score_mean": finite_mean(scores),
        "score_median": finite_median(scores),
        "score_min": float(np.nanmin(scores)) if scores and not all(is_nan(x) for x in scores) else math.nan,
        "score_max": float(np.nanmax(scores)) if scores and not all(is_nan(x) for x in scores) else math.nan,
        "score_at_k": scores[-1] if scores else math.nan,
    }
    row.update(compute_step_features(triples, analysis, step_threshold))
    row["main_bottleneck"] = classify_bottleneck(
        answer_any=answer_any,
        gold_hit_count=gold_hit_count,
        has_gold=has_gold,
        reachability=reachability,
        full_gold_covered=full_gold_covered,
        offpath_edge_ratio=offpath_edge_ratio,
        offpath_node_ratio=offpath_node_ratio,
        noise_edge_threshold=noise_edge_threshold,
        noise_node_threshold=noise_node_threshold,
    )

    context = {
        "triples": triples,
        "scores": scores,
        "gold_set": gold_set,
        "gold_undirected": {frozenset((h, t)) for h, _, t in gold_set},
        "topic_entities": topic_entities,
        "answer_entities": answer_entities,
        "gold_nodes": gold_nodes,
        "shortest_path": set(shortest_path),
    }
    return row, context


def aggregate(rows: list[dict], k: int) -> dict:
    k_rows = [row for row in rows if row["K"] == k]
    summary = {
        "K": k,
        "sample_count": len(k_rows),
    }
    numeric_keys = [
        "selected_edge_count",
        "selected_node_count",
        "duplicate_removed_count",
        "topic_entity_fraction_recall",
        "answer_entity_any_recall",
        "answer_entity_fraction_recall",
        "gold_edge_count",
        "gold_triple_recall",
        "full_gold_covered",
        "gold_node_recall",
        "topic_to_answer_reachability",
        "shortest_topic_answer_hops",
        "first_gold_rank",
        "first_answer_rank",
        "offpath_edge_ratio",
        "offpath_node_ratio",
        "connected_component_count",
        "largest_component_node_fraction",
        "largest_component_edge_fraction",
        "relation_unique_count",
        "top_relation_fraction",
        "relation_entropy",
        "score_mean",
        "score_min",
        "score_at_k",
        "step_coverage",
        "covered_step_count",
        "mean_best_step_score",
        "answer_anchor_edge_fraction",
        "constraint_anchor_edge_fraction",
        "topic_anchor_edge_fraction",
    ]
    for key in numeric_keys:
        summary[key] = finite_mean([row.get(key, math.nan) for row in k_rows])

    bottlenecks = Counter(row["main_bottleneck"] for row in k_rows)
    for name in BOTTLENECK_ORDER:
        summary[f"{name}_rate"] = safe_divide(bottlenecks[name], len(k_rows))
    return summary


def write_csv(path: str | Path, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def dot_escape(text) -> str:
    text = str(text or "")
    text = text.replace("\\", "\\\\").replace('"', '\\"')
    return text.replace("\n", " ")


def compact_label(text: str, limit: int = 42) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def graph_to_dot(sample_id: str, row: dict, context: dict) -> str:
    triples = context["triples"]
    scores = context["scores"]
    topic_entities = context["topic_entities"]
    answer_entities = context["answer_entities"]
    gold_nodes = context["gold_nodes"]
    gold_set = context["gold_set"]
    gold_undirected = context["gold_undirected"]
    shortest_path = context["shortest_path"]
    nodes = sorted(graph_nodes(triples))
    node_ids = {node: f"n{idx}" for idx, node in enumerate(nodes)}

    lines = [
        "graph G {",
        "  graph [rankdir=LR, overlap=false, splines=true, fontsize=11, labelloc=t, labeljust=l];",
        "  node [shape=box, style=\"rounded,filled\", fontname=\"Helvetica\", fontsize=9, margin=0.05];",
        "  edge [fontname=\"Helvetica\", fontsize=8, color=\"#999999\"];",
        (
            f"  label=\"{dot_escape(sample_id)} | {dot_escape(compact_label(row.get('question', ''), 120))}"
            f"\\nK={row['K']} bottleneck={row['main_bottleneck']} "
            f"gold_recall={row.get('gold_triple_recall')} reach={row.get('topic_to_answer_reachability')}\";"
        ),
    ]

    for node in nodes:
        if node in topic_entities and node in answer_entities:
            fill = "#c39bd3"
            role = "topic+answer"
        elif node in topic_entities:
            fill = "#85c1e9"
            role = "topic"
        elif node in answer_entities:
            fill = "#82e0aa"
            role = "answer"
        elif node in gold_nodes:
            fill = "#f7dc6f"
            role = "gold-node"
        else:
            fill = "#f8f9f9"
            role = ""
        label = compact_label(node, 36)
        if role:
            label = f"{label}\\n[{role}]"
        lines.append(
            f"  {node_ids[node]} [label=\"{dot_escape(label)}\", fillcolor=\"{fill}\"];"
        )

    for rank, triple in enumerate(triples, start=1):
        head, relation, tail = triple
        score = scores[rank - 1] if rank - 1 < len(scores) else math.nan
        is_gold = triple in gold_set or frozenset((head, tail)) in gold_undirected
        is_path = triple in shortest_path
        color = "#d62728" if is_gold else "#999999"
        penwidth = "3.0" if is_path else ("2.4" if is_gold else "1.0")
        style = "bold" if is_gold or is_path else "solid"
        label = f"{rank}. {relation_tail(relation)}"
        if not is_nan(score):
            label += f"\\n{score:.3f}"
        lines.append(
            f"  {node_ids[head]} -- {node_ids[tail]} "
            f"[label=\"{dot_escape(label)}\", color=\"{color}\", penwidth={penwidth}, style=\"{style}\"];"
        )

    lines.append("}")
    return "\n".join(lines) + "\n"


def select_dot_rows(rows: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.dot_sample_ids:
        requested = {item.strip() for item in args.dot_sample_ids.split(",") if item.strip()}
        return [row for row in rows if row["sample_id"] in requested and row["K"] == args.dot_k]

    candidates = [row for row in rows if row["K"] == args.dot_k]
    if args.dot_mode == "random":
        rng = random.Random(args.seed)
        rng.shuffle(candidates)
    elif args.dot_mode == "bottleneck":
        candidates.sort(
            key=lambda row: (
                BOTTLENECK_ORDER.get(row["main_bottleneck"], 99),
                row.get("gold_triple_recall", math.nan)
                if not is_nan(row.get("gold_triple_recall", math.nan))
                else -1.0,
            )
        )
    return candidates[: args.export_dot]


def export_dot_graphs(
    rows: list[dict],
    contexts: dict[tuple[str, int], dict],
    args: argparse.Namespace,
) -> list[str]:
    if args.export_dot <= 0 and not args.dot_sample_ids:
        return []

    dot_dir = Path(args.dot_dir)
    dot_dir.mkdir(parents=True, exist_ok=True)
    exported = []
    selected = select_dot_rows(rows, args)
    dot_bin = shutil.which("dot") if args.render_dot else None
    for row in selected:
        sample_id = row["sample_id"]
        context = contexts[(sample_id, row["K"])]
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in sample_id)
        dot_path = dot_dir / f"{safe_id}_top{row['K']}.dot"
        dot_path.write_text(graph_to_dot(sample_id, row, context), encoding="utf-8")
        exported.append(str(dot_path))
        if args.render_dot:
            if not dot_bin:
                continue
            png_path = dot_path.with_suffix(".png")
            subprocess.run(
                [dot_bin, "-Tpng", str(dot_path), "-o", str(png_path)],
                check=False,
            )
            if png_path.exists():
                exported.append(str(png_path))
    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze top-K retrieval recall, connectivity, noise, and graph samples."
    )
    parser.add_argument("-p", "--retrieval", required=True, help="retrieval_result_*.pth")
    parser.add_argument("--dataset", choices=["cwq", "webqsp"], default=None)
    parser.add_argument("--split", default="val")
    parser.add_argument("--analysis_path", default=None)
    parser.add_argument(
        "--k_list",
        default="100",
        help="Comma-separated K values, e.g. 50,100,200.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--max_hops", type=int, default=4)
    parser.add_argument("--step_match_threshold", type=float, default=0.12)
    parser.add_argument("--noise_edge_threshold", type=float, default=0.90)
    parser.add_argument("--noise_node_threshold", type=float, default=0.85)
    parser.add_argument("--output_prefix", default="logs/topk_retrieval_analysis")
    parser.add_argument("--export_dot", type=int, default=0, help="Number of sample DOT graphs to export.")
    parser.add_argument("--dot_sample_ids", default=None, help="Comma-separated explicit sample ids to export.")
    parser.add_argument("--dot_mode", choices=["bottleneck", "first", "random"], default="bottleneck")
    parser.add_argument("--dot_k", type=int, default=100)
    parser.add_argument("--dot_dir", default="logs/topk_graphs")
    parser.add_argument("--render_dot", action="store_true", help="Render DOT to PNG if graphviz dot is installed.")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    k_list = [int(item) for item in args.k_list.split(",") if item.strip()]
    if args.dot_k not in k_list:
        k_list.append(args.dot_k)
    k_list = sorted(set(k_list))

    analysis_by_id = {}
    if args.dataset:
        analysis_path = resolve_analysis_path(args.dataset, args.split, args.analysis_path)
        if analysis_path:
            analysis_by_id = load_analysis_by_id(analysis_path)
            print(f"Using question analysis: {analysis_path}")
        else:
            print("Question analysis not found; step/anchor metrics will be weaker.")

    retrieval = torch_load(args.retrieval)
    items = list(retrieval.items())
    if args.start_idx:
        items = items[args.start_idx :]
    if args.limit is not None:
        items = items[: args.limit]

    detail_rows = []
    contexts = {}
    for sample_id, sample in tqdm(items, total=len(items), desc="analyze topK retrieval"):
        analysis = analysis_by_id.get(sample_id) or analysis_by_id.get(str(sample_id), {})
        for k in k_list:
            row, context = compute_sample_metrics(
                sample_id=str(sample_id),
                sample=sample,
                analysis=analysis,
                k=k,
                step_threshold=args.step_match_threshold,
                max_hops=args.max_hops,
                noise_edge_threshold=args.noise_edge_threshold,
                noise_node_threshold=args.noise_node_threshold,
            )
            detail_rows.append(row)
            if k == args.dot_k:
                contexts[(str(sample_id), k)] = context

    summary_rows = [aggregate(detail_rows, k) for k in k_list]

    detail_path = f"{args.output_prefix}_details.csv"
    summary_path = f"{args.output_prefix}_summary.csv"
    json_path = f"{args.output_prefix}_summary.json"
    write_csv(detail_path, detail_rows)
    write_csv(summary_path, summary_rows)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    exported_graphs = export_dot_graphs(detail_rows, contexts, args)

    print("=== Top-K Retrieval Analysis Summary ===")
    for row in summary_rows:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))
    print(f"Saved details: {detail_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved summary json: {json_path}")
    if exported_graphs:
        print("Saved graph files:")
        for path in exported_graphs:
            print(f"  {path}")
    elif args.render_dot and shutil.which("dot") is None:
        print("Graphviz 'dot' not found; DOT files were not rendered to PNG.")


if __name__ == "__main__":
    main()
