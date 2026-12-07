"""Portable regression tests for Tier-3 pipeline, leakage, Atlas, path, env, and helper fixes."""
from __future__ import annotations

import ast
from contextlib import contextmanager, redirect_stdout
import csv
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import dotenv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


@contextmanager
def module_override(name: str, module: types.ModuleType | None):
    previous = sys.modules.get(name)
    if module is None:
        sys.modules.pop(name, None)
    else:
        sys.modules[name] = module
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def _build_strict_fake_pyarrow():
    """Create a strict PyArrow/Parquet test double that catches schema drift across batches."""
    pa = types.ModuleType("pyarrow")
    pq = types.ModuleType("pyarrow.parquet")

    class FakeField:
        def __init__(self, name: str, field_type):
            self.name = name
            self.type = field_type

        def __eq__(self, other):
            return isinstance(other, FakeField) and self.name == other.name and self.type == other.type

        def __repr__(self):
            return f"Field({self.name!r}, {self.type!r})"

    class FakeSchema:
        def __init__(self, fields):
            self.fields = tuple(fields)
            self.names = [f.name for f in self.fields]

        def field(self, name: str):
            for f in self.fields:
                if f.name == name:
                    return f
            raise KeyError(name)

        def __eq__(self, other):
            return isinstance(other, FakeSchema) and self.fields == other.fields

        def __repr__(self):
            return f"Schema({self.fields!r})"

    class FakeArray:
        def __init__(self, values, array_type):
            self.values = list(values)
            self.type = array_type

        def __len__(self):
            return len(self.values)

    class FakeFixedSizeListArray:
        @staticmethod
        def from_arrays(flat_array, dim: int):
            vals = flat_array.values
            grouped = [vals[i : i + dim] for i in range(0, len(vals), dim)]
            return FakeArray(grouped, ("fixed_size_list", flat_array.type, dim))

    class FakeTable:
        def __init__(self, schema: FakeSchema, columns: dict[str, FakeArray]):
            self.schema = schema
            self.columns = columns

        @classmethod
        def from_pylist(cls, rows, schema=None):
            if schema is None:
                keys = list(rows[0].keys()) if rows else []
                fields = []
                columns = {}
                for k in keys:
                    vals = [r.get(k) for r in rows]
                    inferred = "null" if all(v is None for v in vals) else "string"
                    fields.append(FakeField(k, inferred))
                    columns[k] = FakeArray(vals, inferred)
                return cls(FakeSchema(fields), columns)
            columns = {}
            for f in schema.fields:
                vals = [r.get(f.name) for r in rows]
                columns[f.name] = FakeArray(vals, f.type)
            return cls(schema, columns)

        @classmethod
        def from_arrays(cls, arrays, names=None, schema=None):
            if schema is not None:
                if len(arrays) != len(schema.fields):
                    raise ValueError("Array count does not match schema")
                columns = {}
                for arr, field in zip(arrays, schema.fields):
                    if arr.type != field.type:
                        raise ValueError(
                            f"Column {field.name!r} type mismatch: {arr.type!r} != {field.type!r}"
                        )
                    columns[field.name] = arr
                return cls(schema, columns)
            fields = [FakeField(name, arr.type) for name, arr in zip(names, arrays)]
            return cls(FakeSchema(fields), dict(zip(names, arrays)))

    written_batches = []
    writer_schemas = []

    class FakeParquetWriter:
        def __init__(self, path, schema, compression=None):
            self.path = Path(path)
            self.schema = schema
            self.compression = compression
            self.closed = False
            writer_schemas.append(schema)

        def write_table(self, table: FakeTable):
            if table.schema != self.schema:
                raise ValueError(
                    f"Table schema does not match writer schema:\n{table.schema}\n!=\n{self.schema}"
                )
            written_batches.append(table)

        def close(self):
            self.closed = True

    def fake_array(values, type=None):
        vals = list(values)
        if type is None:
            inferred = "null" if all(v is None for v in vals) else "string"
            return FakeArray(vals, inferred)
        if isinstance(type, tuple) and type[0] == "fixed_size_list":
            dim = type[2]
            for item in vals:
                if item is not None and len(item) != dim:
                    raise ValueError(f"Expected vector of dim {dim}, got {len(item)}")
        return FakeArray(vals, type)

    pa.string = lambda: "string"
    pa.float32 = lambda: "float32"
    pa.list_ = lambda item_type, list_size=-1: (
        ("fixed_size_list", item_type, list_size) if list_size >= 0 else ("list", item_type)
    )
    pa.field = lambda name, field_type: FakeField(name, field_type)
    pa.schema = lambda fields: FakeSchema(fields)
    pa.array = fake_array
    pa.FixedSizeListArray = FakeFixedSizeListArray
    pa.Table = FakeTable
    pa.parquet = pq
    pq.ParquetWriter = FakeParquetWriter

    return pa, pq, writer_schemas, written_batches


class OfflineTestCase(unittest.TestCase):
    def setUp(self):
        self.connect = patch.object(socket.socket, "connect", side_effect=AssertionError("Unexpected real network"))
        self.create_connection = patch.object(socket, "create_connection", side_effect=AssertionError("Unexpected real network"))
        self.connect.start()
        self.create_connection.start()
        self.addCleanup(self.connect.stop)
        self.addCleanup(self.create_connection.stop)


class AtlasExportRegressionTest(OfflineTestCase):
    def test_export_atlas_dataset_parse_markdown_meta_extracts_fields(self):
        module = load_module("atlas_dataset_export", ROOT / "scripts/tools/export_embedding_atlas_dataset.py")
        sample_md = """# Electricity, high voltage, production mix

**Entity:** Process
**UUID:** `0a0bf34e-6af3-3f63-a1f5-6032e1eca2e5`
**Version:** 03.11.000
**Data Set Type:** Unit process, single operation
**Classification:** 3510:Electric power generation
**CAS:** 124-38-9
**EC Number:** 204-696-9
"""
        meta = module.parse_markdown_meta(sample_md)
        self.assertEqual(meta["title"], "Electricity, high voltage, production mix")
        self.assertEqual(meta["entity"], "Process")
        self.assertEqual(meta["uuid"], "0a0bf34e-6af3-3f63-a1f5-6032e1eca2e5")
        self.assertEqual(meta["version"], "03.11.000")
        self.assertEqual(meta["data_set_type"], "Unit process, single operation")
        self.assertEqual(meta["classification"], "3510:Electric power generation")
        self.assertEqual(meta["cas"], "124-38-9")
        self.assertEqual(meta["ec_number"], "204-696-9")

    def test_export_atlas_markdown_dir_write_parquet_explicit_schema_across_mixed_batches(self):
        module = load_module("atlas_markdown_export", ROOT / "scripts/tools/export_embedding_atlas_markdown_dir.py")
        flow_rec = module.Record(
            id="flow-1",
            kind="flow",
            uuid="u-flow",
            version="01.00.000",
            title="Carbon dioxide",
            entity="Flow",
            location=None,
            classification="Emissions to air",
            data_set_type=None,
            reference_flow=None,
            functional_unit=None,
            cas="124-38-9",
            ec_number="204-696-9",
            file_path="flows/flow-1.md",
            text="# Carbon dioxide",
            meta_json="{}",
        )
        proc_rec = module.Record(
            id="proc-1",
            kind="process",
            uuid="u-proc",
            version="01.00.000",
            title="Steel production",
            entity="Process",
            location="CN",
            classification="2410:Basic iron and steel",
            data_set_type="Unit process",
            reference_flow="1 kg steel",
            functional_unit="1 kg",
            cas=None,
            ec_number=None,
            file_path="processs/proc-1.md",
            text="# Steel production",
            meta_json="{}",
        )

        pa, pq, writer_schemas, written_batches = _build_strict_fake_pyarrow()
        with module_override("pyarrow", pa), module_override("pyarrow.parquet", pq), tempfile.TemporaryDirectory() as tmp:
            module.write_parquet(Path(tmp) / "out.parquet", iter([flow_rec, proc_rec]), batch_size=1)
        self.assertEqual(len(writer_schemas), 1)
        self.assertEqual(len(written_batches), 2)
        self.assertTrue(all(f.type == "string" for f in writer_schemas[0].fields))
        self.assertEqual(writer_schemas[0].names, list(module.SCALAR_FIELD_NAMES))

    def test_export_atlas_markdown_dir_write_parquet_with_vectors_handles_missing_vectors_both_orders(self):
        module = load_module("atlas_markdown_export_vec", ROOT / "scripts/tools/export_embedding_atlas_markdown_dir.py")
        rec_with_vec = module.Record(
            id="doc-present",
            kind="flow",
            uuid="u1",
            version="01.00.000",
            title="Flow A",
            entity="Flow",
            location=None,
            classification=None,
            data_set_type=None,
            reference_flow=None,
            functional_unit=None,
            cas="124-38-9",
            ec_number=None,
            file_path="flows/doc-present.md",
            text="flow text",
            meta_json="{}",
        )
        rec_missing_vec = module.Record(
            id="doc-missing",
            kind="process",
            uuid="u2",
            version="01.00.000",
            title="Process B",
            entity="Process",
            location="DE",
            classification=None,
            data_set_type="Unit process",
            reference_flow="1 kWh",
            functional_unit=None,
            cas=None,
            ec_number=None,
            file_path="processs/doc-missing.md",
            text="process text",
            meta_json="{}",
        )
        emb = np.array([[0.25, 0.5, 0.75, 1.0]], dtype=np.float32)
        caches = {"ft": ({"doc-present": 0}, emb)}

        for order in ([rec_with_vec, rec_missing_vec], [rec_missing_vec, rec_with_vec]):
            pa, pq, writer_schemas, written_batches = _build_strict_fake_pyarrow()
            with module_override("pyarrow", pa), module_override("pyarrow.parquet", pq), tempfile.TemporaryDirectory() as tmp:
                module.write_parquet_with_vectors(Path(tmp) / "out.parquet", iter(order), batch_size=1, vector_caches=caches)
            self.assertEqual(len(writer_schemas), 1)
            self.assertEqual(len(written_batches), 2)
            self.assertEqual(writer_schemas[0].field("vector_ft").type, ("fixed_size_list", "float32", 4))


class DataPrepLeakageRegressionTest(OfflineTestCase):
    def test_data_prep_imports_cleanly_without_datasets_or_pandas(self):
        self.assertNotIn("datasets", sys.modules)
        from src.prep import data_prep

        self.assertEqual(data_prep.build_doc_id({"dataset_uuid": "abc", "dataset_version": "01.00.000"}), "abc|01.00.000")
        self.assertEqual(data_prep.build_doc_id({"dataset_uuid": "abc", "dataset_version": float("nan")}), "abc")

    def test_group_split_eliminates_doc_query_and_negative_leakage(self):
        from src.prep.data_prep import split_and_save

        rows = []
        idx = 0
        for doc_idx in range(6):
            doc_id = f"doc-{doc_idx}|01.00.000"
            doc_text = f"# Document {doc_idx}\nUnique body for document {doc_idx}"
            # Include one intentionally shared query across ALL docs to verify cross-split dedup
            for query in [f"unique query A for doc {doc_idx}", f"unique query B for doc {doc_idx}", "shared cross-doc query"]:
                rows.append(
                    {
                        "id": str(idx),
                        "query": query,
                        "doc_text": doc_text,
                        "doc_id": doc_id,
                        "prompt": "",
                    }
                )
                idx += 1

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            train, test = split_and_save(
                rows,
                doc_df=None,
                output_dir=tmp,
                test_size=0.33,
                random_seed=42,
                neg_num=3,
            )

            train_file = [json.loads(line) for line in (Path(tmp) / "training.json").read_text(encoding="utf-8").splitlines() if line]
            test_queries = [json.loads(line) for line in (Path(tmp) / "test_queries.jsonl").read_text(encoding="utf-8").splitlines() if line]
            corpus = [json.loads(line) for line in (Path(tmp) / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if line]
            qrels = [json.loads(line) for line in (Path(tmp) / "test_qrels.jsonl").read_text(encoding="utf-8").splitlines() if line]

        self.assertTrue(train)
        self.assertTrue(test)
        self.assertEqual(len(train_file), len(train))

        train_doc_ids = {row["doc_id"] for row in train_file}
        test_doc_ids = {row["docid"] for row in qrels}
        self.assertTrue(train_doc_ids)
        self.assertTrue(test_doc_ids)
        self.assertTrue(train_doc_ids.isdisjoint(test_doc_ids), "Train and test doc_ids must be disjoint")

        train_queries = {row["query"].strip() for row in train_file}
        test_query_texts = {row["text"].strip() for row in test_queries}
        self.assertTrue(train_queries.isdisjoint(test_query_texts), "Cross-split duplicate queries must be removed from test")
        self.assertNotIn("shared cross-doc query", test_query_texts)

        corpus_map = {row["id"]: row["text"] for row in corpus}
        train_doc_texts = {corpus_map[doc_id] for doc_id in train_doc_ids}
        test_doc_texts = {corpus_map[doc_id] for doc_id in test_doc_ids}

        for row in train_file:
            self.assertEqual(len(row["neg"]), 3)
            for neg_text in row["neg"]:
                self.assertIn(neg_text, train_doc_texts, "Negatives must come strictly from training docs")
                self.assertNotIn(neg_text, test_doc_texts, "Test docs must never leak into training negatives")
                self.assertNotIn(neg_text, row["pos"], "Positive doc must never appear in its own negatives")

        self.assertEqual({row["qid"] for row in qrels}, {row["id"] for row in test_queries})
        self.assertTrue(test_doc_ids.issubset(set(corpus_map.keys())))

    def test_hard_negative_injection_blocks_test_docs_and_positive(self):
        from src.prep.data_prep import split_and_save

        rows = [
            {"id": str(i), "query": f"query {i}", "doc_text": f"doc text {i}", "doc_id": f"d{i}", "prompt": ""}
            for i in range(4)
        ]
        # Discover which doc lands in test for seed=7 by running once, then attempt injecting it
        with tempfile.TemporaryDirectory() as tmp1, redirect_stdout(StringIO()):
            train0, test0 = split_and_save(rows, None, tmp1, test_size=0.25, random_seed=7, neg_num=1)
        target_train_id = train0[0]["id"]
        target_pos_text = train0[0]["pos"][0]
        leaked_test_text = test0[0]["doc_text"]
        valid_train_hard_neg = next(r["pos"][0] for r in train0 if r["pos"][0] != target_pos_text)

        hard_map = {target_train_id: [leaked_test_text, target_pos_text, valid_train_hard_neg]}
        with tempfile.TemporaryDirectory() as tmp2, redirect_stdout(StringIO()):
            train1, _ = split_and_save(
                rows,
                None,
                tmp2,
                test_size=0.25,
                random_seed=7,
                neg_num=0,
                hard_neg_map=hard_map,
            )
        target_row = next(r for r in train1 if r["id"] == target_train_id)
        self.assertEqual(target_row["neg"], [valid_train_hard_neg])


class PrepareFtDataScriptRegressionTest(OfflineTestCase):
    def test_prepare_ft_data_main_unpacks_train_and_writes_clean_splits(self):
        script = load_module("prepare_ft_data_script", ROOT / "scripts/pipeline/03_prepare_ft_data.py")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "raw.csv"
            out_dir = Path(tmp) / "out"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["query", "dataset_uuid", "dataset_version", "dataset_content", "dataset_type"],
                )
                writer.writeheader()
                for i in range(6):
                    dtype = "process" if i % 2 == 0 else "flow"
                    writer.writerow(
                        {
                            "query": f"query {i} alpha",
                            "dataset_uuid": f"uuid-{i}",
                            "dataset_version": "01.00.000",
                            "dataset_content": f"content for {i}",
                            "dataset_type": dtype,
                        }
                    )
                    writer.writerow(
                        {
                            "query": f"query {i} beta",
                            "dataset_uuid": f"uuid-{i}",
                            "dataset_version": "01.00.000",
                            "dataset_content": f"content for {i}",
                            "dataset_type": dtype,
                        }
                    )

            stdout = StringIO()
            with redirect_stdout(stdout):
                script.main(["--data_path", str(csv_path), "--output_dir", str(out_dir), "--neg_num", "2", "--test_size", "0.33"])

            output_text = stdout.getvalue()
            self.assertIn("Sample from training data:", output_text)
            for name in ("training.json", "test_queries.jsonl", "corpus.jsonl", "test_qrels.jsonl"):
                self.assertTrue((out_dir / name).exists())

    def test_prepare_ft_data_main_guards_empty_train(self):
        script = load_module("prepare_ft_data_empty", ROOT / "scripts/pipeline/03_prepare_ft_data.py")
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "empty.csv"
            out_dir = Path(tmp) / "out"
            csv_path.write_text("query,dataset_uuid,dataset_version,dataset_content,dataset_type\n", encoding="utf-8")
            stdout = StringIO()
            with redirect_stdout(stdout):
                script.main(["--data_path", str(csv_path), "--output_dir", str(out_dir), "--neg_num", "2"])
            self.assertIn("No training samples available", stdout.getvalue())


class FinetuneScriptRegressionTest(OfflineTestCase):
    def test_build_st_training_columns_wires_hard_negatives_and_respects_modes(self):
        from src.prep.data_prep import build_st_training_columns

        # With explicit negatives -> triplet columns preserve all negatives
        triplets = build_st_training_columns(
            [
                {"query": "q1", "pos": ["p1"], "neg": ["rand1", "hard1"]},
                {"query": "q2", "pos": ["p2"], "neg": ["rand2", "hard2"]},
            ]
        )
        self.assertEqual(set(triplets.keys()), {"anchor", "positive", "negative"})
        self.assertEqual(triplets["negative"], ["rand1", "hard1", "rand2", "hard2"])

        # Capped max_negatives=1 retains appended hard negative from tail
        capped = build_st_training_columns(
            [
                {"query": "q1", "pos": ["p1"], "neg": ["rand1", "hard1"]},
                {"query": "q2", "pos": ["p2"], "neg": ["rand2", "hard2"]},
            ],
            max_negatives=1,
        )
        self.assertEqual(capped["negative"], ["hard1", "hard2"])

        # Pair-only when no negatives present or max_negatives == 0
        pairs_none = build_st_training_columns([{"query": "q1", "pos": ["p1"], "neg": []}])
        self.assertEqual(set(pairs_none.keys()), {"anchor", "positive"})
        pairs_zero = build_st_training_columns([{"query": "q1", "pos": ["p1"], "neg": ["hard1"]}], max_negatives=0)
        self.assertEqual(set(pairs_zero.keys()), {"anchor", "positive"})

        # Mixed rows with/without negatives do not drop rows or emit None
        with redirect_stdout(StringIO()):
            mixed = build_st_training_columns(
                [
                    {"query": "q1", "pos": ["p1"], "neg": ["hard1"]},
                    {"query": "q2", "pos": ["p2"], "neg": []},
                ]
            )
        self.assertEqual(set(mixed.keys()), {"anchor", "positive", "negative"})
        self.assertEqual(len(mixed["anchor"]), 2)
        self.assertEqual(mixed["negative"][0], "hard1")
        self.assertEqual(mixed["negative"][1], "p1")

    def test_finetune_scripts_fix_paths_and_remove_unconditional_overwrites(self):
        sh_text = (ROOT / "scripts/pipeline/04_finetune_st.sh").read_text(encoding="utf-8")
        self.assertNotIn("scripts/finetune_st.py", sh_text)
        self.assertNotIn("scripts/evaluate_st.py", sh_text)
        self.assertIn("scripts/pipeline/04_finetune_st.py", sh_text)
        self.assertIn("scripts/pipeline/07_evaluate_st.py", sh_text)
        # Ensure TRAIN_DATA="$TRAIN_DATA_BASE" only appears inside the else branch, never unconditionally after fi
        after_fi = sh_text.split("\nfi\n", 1)[1]
        self.assertNotIn('TRAIN_DATA="$TRAIN_DATA_BASE"', after_fi)

        py_text = (ROOT / "scripts/pipeline/04_finetune_st.py").read_text(encoding="utf-8")
        self.assertNotIn("\nDEFAULT_TRAIN_DATA = DEFAULT_TRAIN_DATA_BASE\n", py_text)


class ScriptPathRegressionTest(OfflineTestCase):
    TARGET_SCRIPTS = (
        "scripts/pipeline/02_generate_queries.py",
        "scripts/pipeline/02_generate_single.py",
        "scripts/pipeline/03_prepare_ft_data.py",
        "scripts/pipeline/05_cache_embeddings.py",
        "scripts/pipeline/06_evaluate_cached.py",
        "scripts/tools/compare_pair_similarity.py",
        "scripts/tools/evaluate_similarity_gaps.py",
        "scripts/tools/mine_hard_negatives.py",
        "scripts/tools/upload_hf_model.py",
        "scripts/tools/download_model.py",
    )

    def test_all_ten_scripts_resolve_repo_root_with_parents_2(self):
        for rel in self.TARGET_SCRIPTS:
            text = (ROOT / rel).read_text(encoding="utf-8")
            with self.subTest(script=rel):
                self.assertNotIn("parents[1]", text)
                self.assertNotIn("Path(__file__).parent.parent", text)
                self.assertIn("parents[2]", text)

    def test_portable_scripts_resolve_default_data_dirs_under_repo_root(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(dotenv, "load_dotenv", return_value=False), \
             module_override("src.config.model", None), \
             module_override("src.utils.llm_generate_query", None):
            q_mod = load_module("gen_queries_path_check", ROOT / "scripts/pipeline/02_generate_queries.py")
            s_mod = load_module("gen_single_path_check", ROOT / "scripts/pipeline/02_generate_single.py")
            d_mod = load_module("download_model_path_check", ROOT / "scripts/tools/download_model.py")

        self.assertEqual(q_mod.ROOT_PATH, ROOT)
        self.assertEqual(q_mod.DEFAULT_OUTPUT_FILE, ROOT / "data" / "tiangong_lca_embedding_dataset.csv")
        self.assertEqual(s_mod.ROOT_PATH, ROOT)
        self.assertEqual(s_mod.DEFAULT_OUTPUT_FILE, ROOT / "data" / "lca_embedding_dataset.csv")
        self.assertEqual(d_mod.ROOT_DIR, ROOT)
        self.assertEqual(d_mod.MODEL_BASE_DIR, ROOT / "data" / "model")

    def test_evaluate_similarity_gaps_output_html_defaults_empty(self):
        path = ROOT / "scripts/tools/evaluate_similarity_gaps.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parse_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
        output_html_default = None
        for node in ast.walk(parse_fn):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--output_html":
                    for kw in node.keywords:
                        if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                            output_html_default = kw.value.value
        self.assertEqual(output_html_default, "")


class EnvAndEmbeddingRegressionTest(OfflineTestCase):
    def test_config_model_uses_os_environ_without_dotenv_and_env_takes_precedence(self):
        # Case 1: No .env file, keys set purely via os.environ
        with patch.dict(
            os.environ,
            {"DASHSCOPE_API_KEY": "env-dash", "SILICONFLOW_API_KEY": "env-sf"},
            clear=True,
        ), patch.object(dotenv, "load_dotenv", return_value=False):
            cfg = load_module("config_env_only", ROOT / "src/config/model.py")
            self.assertEqual(cfg.DASHSCOPE_API_KEY, "env-dash")
            self.assertEqual(cfg.SILICONFLOW_API_KEY, "env-sf")

        # Case 2: Both .env and os.environ exist -> os.environ wins
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text("DASHSCOPE_API_KEY=file-dash\nSILICONFLOW_API_KEY=file-sf\n", encoding="utf-8")
            real_load = dotenv.load_dotenv
            with patch.dict(os.environ, {"DASHSCOPE_API_KEY": "override-dash"}, clear=True), \
                 patch.object(dotenv, "load_dotenv", side_effect=lambda: real_load(env_path)):
                cfg2 = load_module("config_env_precedence", ROOT / "src/config/model.py")
                self.assertEqual(cfg2.DASHSCOPE_API_KEY, "override-dash")
                self.assertEqual(cfg2.SILICONFLOW_API_KEY, "file-sf")

        # Case 3: Neither .env nor env vars -> loads cleanly with None
        with patch.dict(os.environ, {}, clear=True), patch.object(dotenv, "load_dotenv", return_value=False):
            cfg3 = load_module("config_empty", ROOT / "src/config/model.py")
            self.assertIsNone(cfg3.DASHSCOPE_API_KEY)
            self.assertIsNone(cfg3.SILICONFLOW_API_KEY)

    def test_llm_generate_query_imports_without_api_key_or_dotenv(self):
        fake_cfg = types.ModuleType("src.config.model")
        fake_cfg.DASHSCOPE_API_KEY = None
        fake_cfg.DASHSCOPE_API_URL = "https://dashscope.invalid/v1"
        with patch.dict(os.environ, {}, clear=True), module_override("src.config.model", fake_cfg):
            mod = load_module("llm_gen_no_key", ROOT / "src/utils/llm_generate_query.py")
            self.assertIn("Chemical/Material identity", mod.build_system_prompt("flow"))
            self.assertIn("Material/Process", mod.build_system_prompt("process"))
            self.assertIsNone(mod._client)

    def test_embedding_remote_passes_timeout_and_validates_empty_data(self):
        calls = []

        class FakeResponse:
            def __init__(self, status_code: int, payload, text: str = ""):
                self.status_code = status_code
                self._payload = payload
                self.text = text

            def json(self):
                return self._payload

        responses = [
            FakeResponse(200, {"data": [{"embedding": [0.1, 0.2, 0.3]}]}),
            FakeResponse(200, {"data": []}),
            FakeResponse(200, {}),
            FakeResponse(200, {"data": [{}]}),
            FakeResponse(500, {}, text="upstream error"),
        ]

        fake_requests = types.ModuleType("requests")

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
            return responses.pop(0)

        fake_requests.post = fake_post

        fake_cfg = types.ModuleType("src.config.model")
        fake_cfg.SILICONFLOW_API_KEY = "sf-test-key"
        fake_cfg.SILICONFLOW_API_URL = "https://siliconflow.invalid/v1"

        with module_override("requests", fake_requests), module_override("src.config.model", fake_cfg):
            emb_mod = load_module("embedding_remote_test", ROOT / "src/embedding.py")
            vec = emb_mod._get_remote_embedding("hello world", "Qwen/Qwen3-Embedding-0.6B")
            self.assertEqual(vec, [0.1, 0.2, 0.3])
            self.assertEqual(calls[0]["timeout"], 30)

            for _ in range(3):
                with self.assertRaises(ValueError):
                    emb_mod._get_remote_embedding("bad payload", "Qwen/Qwen3-Embedding-0.6B")

            self.assertIsNone(emb_mod._get_remote_embedding("server error", "Qwen/Qwen3-Embedding-0.6B"))
            self.assertTrue(all(call["timeout"] == 30 for call in calls))


class MetricsAndDeadFilesRegressionTest(OfflineTestCase):
    def test_metrics_helpers_and_mrr(self):
        from src.eval.metrics import evaluate_mrr, format_results, maybe_normalize

        arr = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        np.testing.assert_array_equal(maybe_normalize(arr, False), arr)
        normed = maybe_normalize(arr, True)
        np.testing.assert_allclose(normed[0], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(normed[1], [0.0, 0.0], atol=1e-6)

        qrels = {"q1": {"d1": 1}, "q2": {"d2": 1}}
        results = {
            "q1": {"d1": 0.9, "d2": 0.1},
            "q2": {"d1": 0.8, "d2": 0.7},
            "q_unjudged": {"d1": 0.5},
        }
        mrr = evaluate_mrr(qrels, results, [1, 2])
        self.assertEqual(mrr["MRR@1"], 0.5)
        self.assertEqual(mrr["MRR@2"], 0.75)

        formatted = format_results(
            "ft",
            {"ndcg": {"NDCG@10": 0.8}, "recall": {"Recall@10": 0.9}, "mrr": {"MRR@10": 0.7}, "map": {"MAP@10": 0.6}},
        )
        self.assertEqual(formatted, {"alias": "ft", "NDCG@10": 0.8, "Recall@10": 0.9, "MRR@10": 0.7, "MAP@10": 0.6})

    def test_dead_files_removed(self):
        self.assertFalse((ROOT / "src/report/render.py").exists())
        self.assertFalse((ROOT / "config/ds_stage2.json").exists())


if __name__ == "__main__":
    unittest.main()
