---
title: domain-embedding AI Working Guide
docType: contract
scope: repo
status: active
authoritative: true
owner: domain-embedding
language: en
whenToUse:
  - when a task may change LCA embedding data preparation, fine-tuning, cached evaluation, reporting, or model packaging assets
  - when deciding whether work belongs in this repository, in tiangong-lca-mcp, or in a product/runtime repo
  - when routing from the workspace root into embedding-model
whenToUpdate:
  - when pipeline stages, runtime prerequisites, or ownership boundaries change
  - when canonical script entrypoints or dataset assumptions change
  - when the repo-local AI bootstrap docs under ai/ change
checkPaths:
  - AGENTS.md
  - README.md
  - README.ZH.md
  - TODO.md
  - ai/**/*.yaml
  - .githooks/**
  - pyproject.toml
  - uv.lock
  - src/**
  - scripts/**
  - tests/**
  - config/**
  - environments/**
  - docs/releases/**
  - data/**
  - analysis/**
  - report.md
  - report.ZH.md
lastReviewedAt: 2026-12-07
lastReviewedCommit: 6bc74c2ee64a0509fb0e2263cab96a7fefa9f108
lastReviewedNote: "Issue #96 Tier-3 audit fixes: group-split data_prep by doc_id with cross-split query deduplication and train-only negative sampling, fixed 03_prepare_ft_data unpacking/empty guard, fixed 04_finetune_st paths/overwrites/hard-negative wiring, fixed 10 scripts repo-root/sys.path and evaluate_similarity_gaps --output_html default, fixed Atlas regex & explicit Parquet schemas, updated config/LLM/embedding env loading and timeout/data guards, added deterministic Supabase export ordering, added portable regression tests, and removed zero-reference dead files (src/report/render.py, config/ds_stage2.json); pyproject.toml, uv.lock, and ML/CUDA contracts unchanged."
related:
  - ai/repo.yaml
  - ai/doc-impact.yaml
  - README.md
  - scripts/README.md
---

# AGENTS.md — domain-embedding AI Working Guide

`lca-domain-embedding` owns the checked-in LCA retrieval embedding experiment pipeline: data preparation, fine-tuning, cached evaluation, reporting, and model packaging helpers. Start here when the task may change how this repository builds or evaluates embedding assets.

## AI Load Order

Load docs in this order:

1. `AGENTS.md`
2. `ai/repo.yaml`
3. `ai/doc-impact.yaml`
4. `README.md` for experiment scope and published-model context
5. `scripts/README.md` when the task touches pipeline entrypoints
6. the relevant pipeline or tool script under `scripts/**`

Do not infer production runtime ownership from this repo's experiment code.

## Repo Ownership

This repo owns:

- `src/**` for reusable embedding, evaluation, reporting, and preprocessing modules
- `scripts/pipeline/**` for the end-to-end experiment pipeline
- `scripts/tools/**` for export, atlas, model packaging, and evaluation helpers
- `config/**`, `data/**`, `analysis/**`, `report*.md`, and `TODO.md` for experiment configuration and durable findings
- `pyproject.toml` for Python runtime and dependency baselines

This repo does not own:

- product search runtime behavior
- MCP transport behavior
- workspace integration state after merge

Route those tasks to:

- `tiangong-lca-mcp` for MCP-exposed search tools or validation endpoints
- the owning product/runtime repo for production query behavior
- `lca-workspace` for root integration after merge

## Runtime Facts

- Repo-local AI-doc maintenance is enforced by the `.githooks/pre-push` hook via `scripts/ai-doc-lint-gate.sh`; `.github/workflows/ai-doc-lint.yml` is manual-only fallback.
- `.github/workflows/portable-python.yml` adds scoped, secretless Python 3.12 PR checks using the existing isolated contracts and syntax baseline. It never syncs the GPU project. `ai/dependency-maintenance.md` owns root-only updater coverage, bounded traffic and CPU-based dependency acceptance.
- Project acceptance, merge and release use CPU-only portable checks and the applicable source/compatibility review. GPU execution and hardware-specific qualification are opt-in investigations.
- Python baseline: `>=3.12`
- Package/dependency manager: `uv`
- dependency/runtime proof: `uv lock --check --python 3.12` and `uv run --isolated --no-project --python 3.12 python scripts/tools/run_portable_tests.py`
- source syntax proof: `python3.12 -m compileall -q src scripts tests`
- TIDAS baseline: exact Python SDK `0.3.0`; `src.pre_process` and the legacy public wrapper delegate to the SDK's canonical `TidasProcess.to_markdown()` instead of duplicating the 0.1 object model
- the root default index remains Aliyun; only OpenAI uses the explicit public PyPI source recorded in `pyproject.toml`; portable proof verifies its root-lock universal wheel bytes/hash/size before local installation, without an index-wide fallback
- portable consumer proof exports frozen root-lock constraints, installs only the TIDAS/supporting-client subset and locked transitives, and rejects unrecorded or training packages before unittest discovery; it does not sync the GPU project
- latest-compatible ML boundary: Sentence Transformers `5.7.x` remains below 6 because 6.0 requires Transformers 5; the released Qwen fine-tuning stack retains exact PEFT `0.13.0`, Transformers `4.51.3`, and Torch `2.9.1`
- CUDA boundary: `faiss-gpu-cu12` and Torch `2.9.1` retain CUDA 12 artifacts; the dependency contract rejects CUDA 13 lock drift
- `faiss-gpu-cu12` publishes Linux x86_64 wheels only, so macOS uses the isolated TIDAS/dependency contracts. Optional CUDA execution uses the reviewed Linux x86_64 CUDA 12 environment.

- Opt-in CPU API diagnostics: `scripts/diagnostics/run_ml_cpu_diagnostics.py` supervises separately provisioned, root-lock/artifact-bound native macOS arm64 rows with actual RSS/time/disk limits and native deny-network confinement. Its random tiny Qwen3/LoRA/trainer stages are outside ordinary portable unittest discovery. Preserve default import failures; explicitly labeled DeepSpeed-first diagnostics do not replace them. Read `scripts/diagnostics/README.md` before provisioning or running. This lane records the tested CPU API behavior; its results support compatibility review for the exact tested tuple. Existing failures and the separately reviewed adoption of #51 remain explicit in #53.

- CPU qualification: `scripts/tools/qualify_cpu_embedding.py` is an offline, resident-model experiment. Its isolated Docker runtime reproduces deployed Torch 2.6.0 CPU and Transformers 4.51.3 without syncing or upgrading the GPU training environment. Bind immutable artifact/data hashes, record cgroup limits and warm sample counts, and use regenerated same-artifact FP32 vectors as a numerical reference; legacy caches lacking binary identity are not production goldens. Historical train-related data does not prove unseen-document generalization.

- Public Nemotron releases: `docs/releases/lca-nemotron-embed-1b.md` owns download, integrity and benchmark usage. `config/releases/` and `config/datasets/` pin Hub commits and every payload's size/SHA256. Download and score tools use the standard library; `environments/nemotron-inference/` independently locks the optional Linux CUDA 12.9 inference runtime. This does not replace the Qwen baseline. The published benchmark uses fixed-five-reference probability coverage/nDCG, not the older Qwen evaluation protocol. Store downloaded weights/data in ignored caches, not Git.

## Hard Boundaries

- Do not treat experiment code here as the source of truth for production search contracts
- Do not change pipeline assumptions without updating the repo contract in the same change
- Do not replace the reviewed Qwen/Transformers 4 + CUDA 12 stack with Sentence Transformers 6, Transformers 5, or CUDA 13 without a separately tracked compatibility review and passing applicable CPU/portable checks
- Do not treat a merged repo PR here as workspace-delivery complete if the root repo still needs a submodule bump

## Workspace Integration

A merged PR in `lca-domain-embedding` is repo-complete, not delivery-complete.

If the change must ship through the workspace:

1. merge the child PR into `lca-domain-embedding`
2. update the `lca-workspace` submodule pointer deliberately
3. complete any later workspace-level validation that depends on the updated embedding assets
