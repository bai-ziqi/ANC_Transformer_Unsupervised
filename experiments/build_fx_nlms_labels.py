"""为一秒 SFANC 数据集构建单文件 FxNLMS 教师标签。"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from anc.fx_nlms import NUMBA_AVAILABLE
from data.fx_nlms_config import (
    DEFAULT_FX_NLMS_CONFIG,
    export_fx_nlms_configuration,
    load_fx_nlms_configuration,
    make_fx_nlms_parameters,
)
from data.fx_nlms_labels import (
    FxNlmsLabelWorkStore,
    initialize_record_worker,
    load_labeling_bundle,
    load_fx_nlms_labels,
    process_record_task,
    record_ids_sha256,
    records_for_split,
)
from utils import dump_json


# 构造单条划分的断点签名；参数、manifest 或路径任何变化都会阻止错误续跑。
def _label_signature(cfg: dict, bundle, split: str, records: list[dict]) -> dict:
    return {
        "format_version": int(cfg["labeling"]["label_format_version"]),
        "split": split,
        "fx_nlms_config_signature": cfg["fx_nlms_config_signature"],
        "manifest_file": bundle.manifest_file,
        "manifest_sha256": bundle.manifest_sha256,
        "environment_signature_sha256": bundle.environment_signature_sha256,
        "filter_length": int(cfg["filter_length"]),
        "frame_samples": int(cfg["sample_rate"] * cfg["features"]["observation_seconds"]),
        "record_count": len(records),
        "record_ids_sha256": record_ids_sha256([str(record["record_id"]) for record in records]),
        "fx_nlms": cfg["fx_nlms"],
    }


# 在 dry-run 模式下只检查 manifest 文件指纹，不读取或计算全部 WAV。
def _dry_run(records: list[dict], split: str) -> None:
    missing = []
    changed = []
    for record in records:
        path = Path(record["path"])
        if not path.is_file():
            missing.append(str(path))
            continue
        stat = path.stat()
        if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
            changed.append(str(path))
    if missing or changed:
        raise ValueError(
            f"{split} dry-run found missing={len(missing)} changed={len(changed)} source files; "
            "rebuild the SFANC manifest."
        )
    print(f"Dry run {split}: {len(records)} records are present and unchanged.", flush=True)


# 合并此前构建过的其他划分记录；配置签名不同则拒绝混用旧标签。
def _load_existing_outputs(root: Path, signature: str) -> tuple[dict, dict]:
    label_manifest_path = root / "label_manifest.json"
    summary_path = root / "summary.json"
    if not label_manifest_path.is_file():
        return {}, {}
    previous_manifest = json.loads(label_manifest_path.read_text(encoding="utf-8"))
    if previous_manifest.get("fx_nlms_config_signature") != signature:
        raise ValueError(
            "Existing label_manifest.json belongs to a different FxNLMS configuration. "
            "Use a new output directory or explicit overwrite."
        )
    previous_summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.is_file() else {}
    )
    return previous_manifest, previous_summary


# 读取并重新校验最终 NPZ，然后再写入跨划分的总 manifest。
def _write_output_metadata(
    cfg: dict,
    bundle,
    artifact_by_split: dict[str, dict],
    config_signature: str,
) -> None:
    root = Path(cfg["labeling"]["output_dir"])
    previous_manifest, previous_summary = _load_existing_outputs(root, config_signature)
    artifacts = dict(previous_manifest.get("artifacts", {}))
    summaries = dict(previous_summary.get("splits", {}))
    for split, artifact in artifact_by_split.items():
        verified = load_fx_nlms_labels(artifact["path"], verify_finite=True)
        if len(verified["record_ids"]) != artifact["records"]:
            raise RuntimeError(f"Finalized {split} label file does not match its record count.")
        artifacts[split] = artifact
        summaries[split] = artifact["summary"]

    dump_json(root / "label_manifest.json", {
        "format_version": int(cfg["labeling"]["label_format_version"]),
        "fx_nlms_config_signature": config_signature,
        "base_config_file": cfg["base_config_file"],
        "base_config_sha256": cfg["base_config_sha256"],
        "fx_nlms_config_file": cfg["fx_nlms_config_file"],
        "fx_nlms_config_sha256": cfg["fx_nlms_config_sha256"],
        "manifest_file": bundle.manifest_file,
        "manifest_sha256": bundle.manifest_sha256,
        "environment_signature_sha256": bundle.environment_signature_sha256,
        "environment_ids": list(bundle.environments),
        "fx_nlms": cfg["fx_nlms"],
        "record_order": "SFANC manifest order filtered by split",
        "artifacts": artifacts,
    })
    dump_json(root / "summary.json", {
        "fx_nlms_config_signature": config_signature,
        "splits": summaries,
        "total_records": sum(int(value["records"]) for value in summaries.values()),
        "total_converged": sum(int(value["converged"]) for value in summaries.values()),
        "total_not_converged": sum(int(value["not_converged"]) for value in summaries.values()),
        "total_errors": sum(int(value["errors"]) for value in summaries.values()),
    })


# 命令入口：按划分构建、续跑、校验并封装单文件标签。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_FX_NLMS_CONFIG))
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "validation", "test"),
        help="覆盖配置中的划分列表。",
    )
    parser.add_argument("--limit", type=int, help="每个划分仅处理前 N 条，用于小规模验证。")
    parser.add_argument("--workers", type=int, help="工作进程数；0 表示自动。")
    parser.add_argument("--overwrite", action="store_true", help="删除本配置管理的旧标签并重新计算。")
    parser.add_argument("--retry-failed", action="store_true", help="重新计算未收敛或异常的记录。")
    parser.add_argument("--dry-run", action="store_true", help="只检查数据和待处理索引，不运行算法。")
    parser.add_argument(
        "--allow-python-fallback",
        action="store_true",
        help="允许在没有 Numba 时使用纯 Python 内核；正式 80,000 条构建不建议使用。",
    )
    args = parser.parse_args()

    if not NUMBA_AVAILABLE and not args.allow_python_fallback:
        parser.error(
            "Numba is not installed. Install numba for production labeling, or use "
            "--allow-python-fallback for a very small test."
        )
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive.")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative.")

    cfg = load_fx_nlms_configuration(args.config)
    bundle = load_labeling_bundle(cfg)
    splits = args.splits or list(cfg["labeling"]["splits"])
    parameters = make_fx_nlms_parameters(cfg)
    workers_setting = args.workers if args.workers is not None else int(cfg["labeling"]["workers"])
    output_dir = Path(cfg["labeling"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    overwrite_requested = bool(args.overwrite or cfg["labeling"]["overwrite"])
    if overwrite_requested:
        for name in ("label_manifest.json", "summary.json"):
            path = output_dir / name
            if path.exists():
                path.unlink()
    export_fx_nlms_configuration(cfg, output_dir / "label_config_snapshot.json")

    split_records = {
        split: records_for_split(bundle.manifest, split, args.limit)
        for split in splits
    }
    for split, records in split_records.items():
        if args.dry_run:
            _dry_run(records, split)
    if args.dry_run:
        print(f"Label output directory: {output_dir}", flush=True)
        return

    artifacts = {}
    for split, records in split_records.items():
        signature = _label_signature(cfg, bundle, split, records)
        signature_payload = json.dumps(
            signature,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        signature_hash = hashlib.sha256(signature_payload.encode("utf-8")).hexdigest()
        store = FxNlmsLabelWorkStore(
            output_dir,
            split,
            records,
            cfg["filter_length"],
            {**signature, "signature_sha256": signature_hash},
            overwrite=overwrite_requested,
        )
        pending = store.pending_indices(
            retry_failed=bool(args.retry_failed or cfg["labeling"]["retry_failed"])
        )
        print(
            f"{split}: records={len(records)}, pending={len(pending)}, "
            f"workers={workers_setting or mp.cpu_count()}",
            flush=True,
        )
        if pending:
            tasks = [(index, records[index]) for index in pending]
            workers = workers_setting or min(mp.cpu_count(), len(tasks))
            workers = max(1, min(workers, len(tasks)))
            progress_interval = int(cfg["labeling"]["progress_interval"])
            completed = 0
            error_messages = []
            context = mp.get_context("spawn")
            with context.Pool(
                processes=workers,
                initializer=initialize_record_worker,
                initargs=(cfg, bundle.environments, parameters),
            ) as pool:
                for item in pool.imap_unordered(process_record_task, tasks, chunksize=1):
                    store.write_result(item)
                    completed += 1
                    if item.error:
                        error_messages.append(item.error)
                    if completed % progress_interval == 0 or completed == len(tasks):
                        store.flush()
                        print(
                            f"{split}: processed {completed}/{len(tasks)} pending records",
                            flush=True,
                        )
            if error_messages:
                print(
                    f"{split}: {len(error_messages)} records raised exceptions; "
                    f"first error follows:\n{error_messages[0]}",
                    flush=True,
                )
        summary = store.summary()
        if summary["pending"]:
            raise RuntimeError(f"{split} still has {summary['pending']} pending records after processing.")
        finalized = store.finalize()
        finalized["summary"] = store.summary()
        artifacts[split] = finalized
        print(
            f"{split}: converged={finalized['converged']}/{finalized['records']}, "
            f"not_converged={finalized['not_converged']}, errors={finalized['errors']}",
            flush=True,
        )

    _write_output_metadata(cfg, bundle, artifacts, cfg["fx_nlms_config_signature"])
    print(f"FxNLMS labels: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
