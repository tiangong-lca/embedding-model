"""
Data preparation utilities for LCA embedding fine-tuning.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover - portable CPU checks run without pandas
    pd = None


def _is_dataframe(obj: Any) -> bool:
    return pd is not None and isinstance(obj, pd.DataFrame)


def _to_records(data: Any) -> List[Dict[str, Any]]:
    if _is_dataframe(data):
        return data.to_dict(orient="records")
    return [dict(row) for row in data]


def _restore_type(records: List[Dict[str, Any]], template: Any, columns: Optional[Sequence[str]] = None) -> Any:
    if _is_dataframe(template):
        if records:
            return pd.DataFrame(records)
        cols = list(columns) if columns is not None else list(template.columns)
        return pd.DataFrame(columns=cols)
    return records


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if pd is not None:
        try:
            result = pd.isna(value)
            if isinstance(result, (bool, np.bool_)):
                return bool(result)
        except (TypeError, ValueError):
            return False
    return False


def _write_jsonl(path: str, records: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False))
            f.write("\n")


def load_hard_negatives(path: str | None) -> Dict[str, List[str]]:
    if not path or not os.path.exists(path):
        return {}
    mapping: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            qid = entry.get("id")
            candidates = entry.get("hard_negatives", [])
            texts = [item["text"] for item in candidates if isinstance(item, dict) and "text" in item]
            if qid and texts:
                mapping[str(qid)] = texts
    return mapping


def balance_sources(
    df: Any,
    source_column: str,
    random_seed: int,
    flow_label: str = "flow",
    process_label: str = "process",
) -> Any:
    """Balance flow and process rows to 1:1 if both are present."""
    records = _to_records(df)
    if not records or source_column not in records[0]:
        print(f"  - Source column '{source_column}' not found, skip balancing")
        return df

    flows = [row for row in records if row.get(source_column) == flow_label]
    processes = [row for row in records if row.get(source_column) == process_label]
    others = [row for row in records if row.get(source_column) not in {flow_label, process_label}]

    flow_count = len(flows)
    process_count = len(processes)

    if flow_count == 0 or process_count == 0:
        print(
            f"  - Skip balancing: counts -> {process_label}: {process_count}, {flow_label}: {flow_count}"
        )
        return df

    target = min(flow_count, process_count)
    rng = np.random.default_rng(random_seed)
    flow_idx = rng.choice(flow_count, size=target, replace=False)
    process_idx = rng.choice(process_count, size=target, replace=False)

    balanced_records = [flows[int(i)] for i in flow_idx] + [processes[int(i)] for i in process_idx] + others
    order = rng.permutation(len(balanced_records))
    balanced_records = [balanced_records[int(i)] for i in order]

    print(
        f"  - Balanced sources to 1:1 ({process_label}: {process_count}->{target}, "
        f"{flow_label}: {flow_count}->{target}); others kept: {len(others)}"
    )
    return _restore_type(balanced_records, df)


def build_doc_id(row: Any) -> str:
    uuid_raw = row.get("dataset_uuid", "")
    version_raw = row.get("dataset_version", "")
    uuid = "" if _is_missing(uuid_raw) else str(uuid_raw).strip()
    version = "" if _is_missing(version_raw) else str(version_raw).strip()
    return f"{uuid}|{version}" if version else uuid


def _deduplicate_docs(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen: set[str] = set()
    docs: List[Dict[str, Any]] = []
    for row in records:
        doc_id = str(row["doc_id"])
        if doc_id in seen:
            continue
        seen.add(doc_id)
        docs.append({"doc_id": doc_id, "doc_text": row["doc_text"]})
    return docs


def split_by_doc_id(
    df: Any,
    test_size: float,
    random_seed: int,
) -> Tuple[Any, Any]:
    """Group-split rows by doc_id and remove cross-split duplicate query texts from test."""
    records = _to_records(df)
    if not records:
        return _restore_type([], df), _restore_type([], df)

    unique_doc_ids = list(dict.fromkeys(str(row["doc_id"]) for row in records))
    if len(unique_doc_ids) < 2 or test_size <= 0:
        test_doc_ids: set[str] = set()
    else:
        if test_size < 1:
            n_test = int(round(len(unique_doc_ids) * test_size))
            n_test = max(1, min(n_test, len(unique_doc_ids) - 1))
        else:
            n_test = min(int(test_size), len(unique_doc_ids) - 1)
        rng = np.random.default_rng(random_seed)
        shuffled = [unique_doc_ids[int(i)] for i in rng.permutation(len(unique_doc_ids))]
        test_doc_ids = set(shuffled[:n_test])

    train_records = [row for row in records if str(row["doc_id"]) not in test_doc_ids]
    raw_test_records = [row for row in records if str(row["doc_id"]) in test_doc_ids]

    train_query_norms = {str(row["query"]).strip() for row in train_records}
    test_records = [
        row for row in raw_test_records if str(row["query"]).strip() not in train_query_norms
    ]
    dropped_overlap = len(raw_test_records) - len(test_records)

    train_doc_count = len({str(row["doc_id"]) for row in train_records})
    test_doc_count = len({str(row["doc_id"]) for row in test_records})
    print(f"  - Grouped split by doc_id: train docs={train_doc_count}, test docs={test_doc_count}")
    if dropped_overlap:
        print(f"  - Removed {dropped_overlap} test row(s) overlapping training query text")

    return _restore_type(train_records, df), _restore_type(test_records, df)


def sample_negatives(df: Any, neg_num: int, random_seed: int) -> Tuple[Any, Any]:
    """Sample negatives strictly within df's own corpus, excluding same doc_id."""
    records = _to_records(df)
    doc_records = _deduplicate_docs(records)
    doc_ids = [d["doc_id"] for d in doc_records]
    doc_texts = [d["doc_text"] for d in doc_records]
    print(f"  - Corpus unique docs: {len(doc_records)}")

    print(f"\n[3/6] Sampling {neg_num} negative texts per query (exclude same doc_id)...")
    rng = np.random.default_rng(random_seed)

    updated: List[Dict[str, Any]] = []
    for row in records:
        doc_id = str(row["doc_id"])
        doc_text = row["doc_text"]
        available_idx = [
            i for i, (d, text) in enumerate(zip(doc_ids, doc_texts))
            if d != doc_id and text != doc_text
        ]
        if not available_idx:
            available_idx = [i for i, d in enumerate(doc_ids) if d != doc_id]

        if neg_num <= 0 or not available_idx:
            sampled_negs: List[str] = []
        else:
            replace_flag = len(available_idx) < neg_num
            sampled_idx = rng.choice(available_idx, size=neg_num, replace=replace_flag)
            sampled_negs = [doc_texts[int(i)] for i in sampled_idx]

        new_row = dict(row)
        new_row["pos"] = [doc_text]
        new_row["neg"] = sampled_negs
        updated.append(new_row)

    return _restore_type(updated, df), _restore_type(doc_records, df, columns=["doc_id", "doc_text"])


def inject_hard_negatives(
    df: Any,
    hard_neg_map: Dict[str, List[str]],
    forbidden_texts: Optional[Iterable[str]] = None,
) -> Any:
    if not hard_neg_map:
        return df
    forbidden = set(forbidden_texts or ())
    records = _to_records(df)
    updated: List[Dict[str, Any]] = []
    for row in records:
        new_row = dict(row)
        negs = list(row.get("neg", []))
        pos_texts = set(row.get("pos", []))
        if "doc_text" in row:
            pos_texts.add(row["doc_text"])
        extras = hard_neg_map.get(str(row.get("id", "")))
        if extras:
            for text in extras:
                if text in forbidden or text in pos_texts:
                    continue
                if text not in negs:
                    negs.append(text)
        new_row["neg"] = negs
        updated.append(new_row)
    return _restore_type(updated, df)


def split_and_save(
    df: Any,
    doc_df: Any,
    output_dir: str,
    test_size: float,
    random_seed: int,
    neg_num: Optional[int] = None,
    hard_neg_map: Optional[Dict[str, List[str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Group-split by doc_id, sample training negatives without test leakage, and save JSONL outputs."""
    records = _to_records(df)
    print(f"  - Dataset prepared with {len(records)} examples")

    train_records, test_records = split_by_doc_id(records, test_size=test_size, random_seed=random_seed)
    test_doc_texts = {row["doc_text"] for row in test_records if "doc_text" in row}

    if neg_num is not None:
        train_records, _ = sample_negatives(train_records, neg_num=neg_num, random_seed=random_seed)
    else:
        cleaned_train: List[Dict[str, Any]] = []
        for row in train_records:
            new_row = dict(row)
            if "pos" not in new_row:
                new_row["pos"] = [new_row["doc_text"]]
            pos_set = set(new_row["pos"])
            existing_negs = list(new_row.get("neg", []))
            new_row["neg"] = [
                text for text in existing_negs
                if text not in test_doc_texts and text not in pos_set
            ]
            cleaned_train.append(new_row)
        train_records = cleaned_train

    if hard_neg_map:
        train_records = inject_hard_negatives(
            train_records,
            hard_neg_map,
            forbidden_texts=test_doc_texts,
        )

    train_output = [
        {
            "id": str(row["id"]),
            "query": row["query"],
            "pos": list(row["pos"]),
            "neg": list(row["neg"]),
            "prompt": row.get("prompt", ""),
            "doc_id": str(row["doc_id"]),
        }
        for row in train_records
    ]

    print(f"  - Training set: {len(train_output)} examples")
    print(f"  - Test set: {len(test_records)} examples")

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "training.json")
    _write_jsonl(train_path, train_output)
    print(f"  - Saved: {train_path}")

    queries_output = [{"id": str(row["id"]), "text": row["query"]} for row in test_records]
    queries_path = os.path.join(output_dir, "test_queries.jsonl")
    _write_jsonl(queries_path, queries_output)
    print(f"  - Saved: {queries_path}")

    corpus_source = _to_records(doc_df) if doc_df is not None else _deduplicate_docs(records)
    corpus_output = [
        {"id": str(row["doc_id"]), "text": row["doc_text"]}
        for row in _deduplicate_docs(corpus_source)
    ]
    corpus_path = os.path.join(output_dir, "corpus.jsonl")
    _write_jsonl(corpus_path, corpus_output)
    print(f"  - Saved: {corpus_path}")

    qrels_output = [
        {"qid": str(row["id"]), "docid": str(row["doc_id"]), "relevance": 1}
        for row in test_records
    ]
    qrels_path = os.path.join(output_dir, "test_qrels.jsonl")
    _write_jsonl(qrels_path, qrels_output)
    print(f"  - Saved: {qrels_path}")

    return train_output, test_records


def build_st_training_columns(
    data: Sequence[Dict[str, Any]],
    max_negatives: Optional[int] = None,
) -> Dict[str, List[str]]:
    """Build Sentence Transformers dataset columns, preserving hard negatives when present.

    - Returns {"anchor", "positive"} when no negatives are present or max_negatives == 0.
    - Returns {"anchor", "positive", "negative"} when negatives are present, retaining the tail
      negatives if capped via max_negatives (so appended mined hard negatives are preserved).
    """
    if max_negatives is not None and max_negatives < 0:
        raise ValueError(f"max_negatives must be >= 0, got {max_negatives}")

    pair_entries: List[Tuple[str, str, List[str]]] = []
    for item in data:
        query = item["query"]
        pos_list = item["pos"] if isinstance(item["pos"], list) else [item["pos"]]
        raw_negs = item.get("neg") or []
        if isinstance(raw_negs, str):
            raw_negs = [raw_negs]

        for pos in pos_list:
            if max_negatives == 0:
                negs: List[str] = []
            else:
                negs = [n for n in raw_negs if isinstance(n, str) and n.strip() and n != pos]
                if max_negatives is not None and len(negs) > max_negatives:
                    negs = negs[-max_negatives:]
            pair_entries.append((query, pos, negs))

    has_any_negatives = any(negs for _, _, negs in pair_entries)
    if not has_any_negatives:
        return {
            "anchor": [query for query, _, _ in pair_entries],
            "positive": [pos for _, pos, _ in pair_entries],
        }

    all_positives = list(dict.fromkeys(pos for _, pos, _ in pair_entries))
    anchors: List[str] = []
    positives: List[str] = []
    negatives: List[str] = []
    backfilled = 0

    for idx, (query, pos, negs) in enumerate(pair_entries):
        if negs:
            for neg in negs:
                anchors.append(query)
                positives.append(pos)
                negatives.append(neg)
        else:
            candidates = [p for p in all_positives if p != pos]
            if not candidates:
                raise ValueError(
                    "Mixed training rows with and without negatives cannot be combined "
                    "when no alternate document exists for backfill."
                )
            anchors.append(query)
            positives.append(pos)
            negatives.append(candidates[idx % len(candidates)])
            backfilled += 1

    if backfilled:
        print(
            f"  [Warning] {backfilled} pair(s) had no explicit negatives; "
            "backfilled 1 in-dataset negative to preserve (anchor, positive, negative) schema."
        )

    return {"anchor": anchors, "positive": positives, "negative": negatives}
