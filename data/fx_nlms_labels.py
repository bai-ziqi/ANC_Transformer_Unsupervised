"""SFANC 数据清单、FxNLMS 标签计算和单文件标签存储。"""
from __future__ import annotations

import hashlib
import json
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from anc.fx_nlms import FxNLMSConfig, run_fx_nlms
from data.environments import load_environments
from data.fx_nlms_config import stable_json_sha256
from data.sfanc import load_noise
from utils import dump_json, sha256


_SUPPORTED_SPLITS = ("train", "validation", "test")
_STATUS_PENDING = 0
_STATUS_CONVERGED = 1
_STATUS_NOT_CONVERGED = 2
_STATUS_ERROR = 3


@dataclass(frozen=True)
class LabelingBundle:
    """保存标签计算所需的 manifest、环境路径和来源指纹。"""

    manifest: dict
    environments: dict
    manifest_file: str
    manifest_sha256: str
    environment_signature_sha256: str


@dataclass(frozen=True)
class RecordLabelResult:
    """一条记录从工作进程返回给主进程的完整结果。"""

    index: int
    record_id: str
    result: object | None
    status_code: int
    error: str


# 计算统一的 record_id 顺序指纹，确保断点文件和 manifest 行顺序一致。
def record_ids_sha256(record_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for value in record_ids:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


# 加载并交叉校验 SFANC manifest 与当前 P/S 环境，标签生成不依赖 Wiener 先验库。
def load_labeling_bundle(cfg: dict) -> LabelingBundle:
    manifest_path = Path(cfg["manifest_file"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"SFANC manifest does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 3 or manifest.get("protocol_mode") != "sfanc":
        raise ValueError("Expected an SFANC format-3 manifest.")
    if manifest.get("partial") and not cfg["labeling"]["allow_partial_manifest"]:
        raise ValueError(
            "SFANC manifest is partial. Use a full manifest or explicitly enable "
            "labeling.allow_partial_manifest."
        )
    for key in ("sample_rate", "filter_length", "primary_length", "secondary_length"):
        if manifest.get(key) != cfg.get(key):
            raise ValueError(f"SFANC manifest differs from config at {key}; rebuild the manifest.")
    if manifest.get("protocol") != cfg["protocol"]:
        raise ValueError("SFANC manifest protocol differs from the label config; rebuild the manifest.")
    if manifest.get("pairing") != cfg["sfanc"].get("pairing", "round_robin"):
        raise ValueError("SFANC manifest pairing differs from the label config.")

    environments = load_environments(cfg)
    if list(environments) != list(manifest.get("environment_ids", [])):
        raise ValueError("SFANC manifest environment ids differ from the configured environments.")
    current_provenance = {
        key: {"sample_rate": value["sample_rate"], **value["provenance"]}
        for key, value in environments.items()
    }
    if manifest.get("environments") != current_provenance:
        raise ValueError("Acoustic paths changed since manifest inspection; rebuild the manifest.")

    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("SFANC manifest contains no records.")
    record_ids = [str(record.get("record_id", "")) for record in records]
    if any(not value for value in record_ids) or len(set(record_ids)) != len(record_ids):
        raise ValueError("SFANC manifest record_ids must be nonempty and unique.")
    known_environments = set(environments)
    if any(record.get("environment_id") not in known_environments for record in records):
        raise ValueError("SFANC manifest references an unknown environment id.")
    return LabelingBundle(
        manifest=manifest,
        environments=environments,
        manifest_file=str(manifest_path.resolve()),
        manifest_sha256=sha256(manifest_path),
        environment_signature_sha256=stable_json_sha256(current_provenance),
    )


# 从 manifest 中选出指定划分，并保持 manifest 原始顺序。
def records_for_split(manifest: dict, split: str, limit: int | None = None) -> list[dict]:
    if split not in _SUPPORTED_SPLITS:
        raise ValueError(f"Unknown SFANC split: {split!r}.")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive integer or None.")
    records = [record for record in manifest["records"] if record.get("split") == split]
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No {split} records are available for FxNLMS labeling.")
    return records


# 对一条一秒记录运行 FxNLMS；这是构建和标定脚本共用的单条记录入口。
def generate_record_label(
    cfg: dict,
    environments: dict,
    record: dict,
    parameters: FxNLMSConfig,
) -> dict[str, object]:
    environment_id = str(record["environment_id"])
    if environment_id not in environments:
        raise ValueError(f"Unknown environment id for record {record['record_id']}: {environment_id}")
    reference = load_noise(record, cfg)
    environment = environments[environment_id]
    algorithm_result = run_fx_nlms(
        reference,
        environment["primary"],
        environment["secondary"],
        parameters,
        initial_filter=np.zeros(parameters.filter_length, dtype=np.float64),
    )
    return {
        "record_id": str(record["record_id"]),
        "environment_id": environment_id,
        **algorithm_result.scalar_metadata(),
        "final_filter": algorithm_result.final_filter,
    }


_WORKER_CFG = None
_WORKER_ENVIRONMENTS = None
_WORKER_PARAMETERS = None


# 初始化工作进程中的只读数据和算法参数，避免每条任务重复传递大对象。
def initialize_record_worker(cfg: dict, environments: dict, parameters: FxNLMSConfig) -> None:
    global _WORKER_CFG, _WORKER_ENVIRONMENTS, _WORKER_PARAMETERS
    _WORKER_CFG = cfg
    _WORKER_ENVIRONMENTS = environments
    _WORKER_PARAMETERS = parameters


# 工作进程入口：计算一条记录，并把算法异常转换为可记录的状态。
def process_record_task(task: tuple[int, dict]) -> RecordLabelResult:
    index, record = task
    try:
        result = generate_record_label(
            _WORKER_CFG,
            _WORKER_ENVIRONMENTS,
            record,
            _WORKER_PARAMETERS,
        )
        status = _STATUS_CONVERGED if result["converged"] else _STATUS_NOT_CONVERGED
        return RecordLabelResult(index, str(record["record_id"]), result, status, "")
    except Exception as exc:  # 主进程需要继续处理其他可恢复的单条异常。
        message = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
        return RecordLabelResult(index, str(record.get("record_id", "")), None, _STATUS_ERROR, message)


# 为每条记录的诊断信息建立固定形状的 work 数组。
class FxNlmsLabelWorkStore:
    """管理单个划分的断点 work 文件和最终单文件标签。"""

    def __init__(
        self,
        output_dir,
        split: str,
        records: list[dict],
        filter_length: int,
        signature: dict,
        *,
        overwrite: bool,
    ):
        self.output_dir = Path(output_dir).resolve()
        self.split = split
        self.records = records
        self.record_ids = [str(record["record_id"]) for record in records]
        self.sample_ids = [str(record["sample_id"]) for record in records]
        self.environment_ids = [str(record["environment_id"]) for record in records]
        self.filter_length = int(filter_length)
        self.count = len(records)
        self.signature = dict(signature)
        self.building_dir = self.output_dir / ".building"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.building_dir.mkdir(parents=True, exist_ok=True)

        stem = split
        self.state_path = self.building_dir / f"{stem}.state.json"
        self.filters_path = self.building_dir / f"{stem}_filters.work.npy"
        self.status_path = self.building_dir / f"{stem}_status.work.npy"
        self.failure_code_path = self.building_dir / f"{stem}_failure_code.work.npy"
        self.actual_repeats_path = self.building_dir / f"{stem}_actual_repeats.work.npy"
        self.coefficient_delta_path = self.building_dir / f"{stem}_coefficient_delta.work.npy"
        self.final_mse_path = self.building_dir / f"{stem}_final_mse.work.npy"
        self.initial_mse_path = self.building_dir / f"{stem}_initial_mse.work.npy"
        self.control_peak_path = self.building_dir / f"{stem}_control_peak.work.npy"
        self.original_residual_mse_path = self.building_dir / f"{stem}_original_residual_mse.work.npy"
        self.original_disturbance_mse_path = self.building_dir / f"{stem}_original_disturbance_mse.work.npy"
        self.final_path = self.output_dir / f"{split}_labels.npz"
        self._dirty = False

        if overwrite:
            self._clear_known_files(include_final=True)
        self._open_or_create()

    # 预先分配固定形状的 memory-map 文件，使 80,000 条标签可以增量写入。
    def _create_memmaps(self) -> None:
        filters = np.lib.format.open_memmap(
            self.filters_path,
            mode="w+",
            dtype=np.float32,
            shape=(self.count, self.filter_length),
        )
        filters[:] = 0.0
        filters.flush()
        status = np.lib.format.open_memmap(
            self.status_path,
            mode="w+",
            dtype=np.uint8,
            shape=(self.count,),
        )
        status[:] = _STATUS_PENDING
        status.flush()
        failure_code = np.lib.format.open_memmap(
            self.failure_code_path,
            mode="w+",
            dtype=np.uint8,
            shape=(self.count,),
        )
        failure_code[:] = 0
        failure_code.flush()
        actual_repeats = np.lib.format.open_memmap(
            self.actual_repeats_path,
            mode="w+",
            dtype=np.int32,
            shape=(self.count,),
        )
        actual_repeats[:] = 0
        actual_repeats.flush()
        for path in (
            self.coefficient_delta_path,
            self.final_mse_path,
            self.initial_mse_path,
            self.control_peak_path,
            self.original_residual_mse_path,
            self.original_disturbance_mse_path,
        ):
            values = np.lib.format.open_memmap(
                path,
                mode="w+",
                dtype=np.float32,
                shape=(self.count,),
            )
            values[:] = 0.0
            values.flush()

    # 验证已有状态与当前配置完全一致，避免混用不同算法参数生成的标签。
    def _validate_state(self, state: dict) -> None:
        if state != self.signature:
            raise ValueError(
                "Existing FxNLMS work files use a different config/manifest signature. "
                "Use overwrite or choose a new output directory."
            )

    # 打开已有 work 文件，或者为新的标签构建创建全套文件。
    def _open_or_create(self) -> None:
        required = (
            self.filters_path,
            self.status_path,
            self.failure_code_path,
            self.actual_repeats_path,
            self.coefficient_delta_path,
            self.final_mse_path,
            self.initial_mse_path,
            self.control_peak_path,
            self.original_residual_mse_path,
            self.original_disturbance_mse_path,
        )
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self._validate_state(state)
            if not all(path.is_file() for path in required):
                raise ValueError("FxNLMS work state exists but one or more work arrays are missing.")
        else:
            if any(path.exists() for path in required):
                raise FileExistsError(
                    "FxNLMS work arrays exist without a matching state file. "
                    "Use overwrite or choose a different output directory."
                )
            if self.final_path.exists():
                raise FileExistsError(
                    "A finalized FxNLMS label file exists without its work state. "
                    "Use overwrite or choose a different output directory."
                )
            self._create_memmaps()
            dump_json(self.state_path, self.signature)

        self.filters = np.load(self.filters_path, mmap_mode="r+")
        self.status = np.load(self.status_path, mmap_mode="r+")
        self.failure_code = np.load(self.failure_code_path, mmap_mode="r+")
        self.actual_repeats = np.load(self.actual_repeats_path, mmap_mode="r+")
        self.coefficient_delta = np.load(self.coefficient_delta_path, mmap_mode="r+")
        self.final_mse = np.load(self.final_mse_path, mmap_mode="r+")
        self.initial_mse = np.load(self.initial_mse_path, mmap_mode="r+")
        self.control_peak = np.load(self.control_peak_path, mmap_mode="r+")
        self.original_residual_mse = np.load(self.original_residual_mse_path, mmap_mode="r+")
        self.original_disturbance_mse = np.load(self.original_disturbance_mse_path, mmap_mode="r+")

    # 只删除本类明确管理的文件；overwrite 必须由调用方显式触发。
    def _clear_known_files(self, *, include_final: bool) -> None:
        paths = [
            self.state_path,
            self.filters_path,
            self.status_path,
            self.failure_code_path,
            self.actual_repeats_path,
            self.coefficient_delta_path,
            self.final_mse_path,
            self.initial_mse_path,
            self.control_peak_path,
            self.original_residual_mse_path,
            self.original_disturbance_mse_path,
        ]
        if include_final:
            paths.append(self.final_path)
        for path in paths:
            if path.exists():
                path.unlink()

    # 返回当前需要计算的索引；已完成、未收敛和异常的记录默认不再重复。
    def pending_indices(self, *, retry_failed: bool) -> list[int]:
        status = np.asarray(self.status)
        if retry_failed:
            return np.flatnonzero(status != _STATUS_CONVERGED).tolist()
        return np.flatnonzero(status == _STATUS_PENDING).tolist()

    # 将一条工作进程结果写入固定行，并最后写状态以支持崩溃后安全恢复。
    def write_result(self, item: RecordLabelResult) -> None:
        if item.index < 0 or item.index >= self.count:
            raise IndexError(f"Result index out of range: {item.index}")
        if self.record_ids[item.index] != item.record_id:
            raise ValueError(
                f"Result record_id mismatch at row {item.index}: "
                f"{item.record_id!r} != {self.record_ids[item.index]!r}"
            )
        if item.result is None:
            self.filters[item.index] = np.nan
            self.actual_repeats[item.index] = 0
            self.coefficient_delta[item.index] = np.nan
            self.final_mse[item.index] = np.nan
            self.initial_mse[item.index] = np.nan
            self.control_peak[item.index] = np.nan
            self.original_residual_mse[item.index] = np.nan
            self.original_disturbance_mse[item.index] = np.nan
            self.failure_code[item.index] = 3 if item.status_code == _STATUS_ERROR else 1
        else:
            result = item.result
            final_filter = np.asarray(result["final_filter"], dtype=np.float32)
            if final_filter.shape != (self.filter_length,):
                raise ValueError(f"Unexpected final_filter shape: {final_filter.shape}")
            if item.status_code == _STATUS_CONVERGED:
                self.filters[item.index] = final_filter
            else:
                self.filters[item.index] = np.nan
            self.actual_repeats[item.index] = int(result["actual_repeats"])
            self.coefficient_delta[item.index] = float(result["coefficient_delta"])
            self.final_mse[item.index] = float(result["final_period_mse"])
            self.initial_mse[item.index] = float(result["initial_period_mse"])
            self.control_peak[item.index] = float(result["control_peak_abs"])
            self.original_residual_mse[item.index] = float(result["original_clip_residual_mse"])
            self.original_disturbance_mse[item.index] = float(result["original_clip_disturbance_mse"])
            self.failure_code[item.index] = 0 if item.status_code == _STATUS_CONVERGED else 1
        self.status[item.index] = int(item.status_code)
        self._dirty = True

    # 批量刷新 work 数组，减少逐条 fsync 带来的 I/O 开销。
    def flush(self) -> None:
        if not self._dirty:
            return
        for array in (
            self.filters,
            self.failure_code,
            self.actual_repeats,
            self.coefficient_delta,
            self.final_mse,
            self.initial_mse,
            self.control_peak,
            self.original_residual_mse,
            self.original_disturbance_mse,
            self.status,
        ):
            array.flush()
        self._dirty = False

    # 将所有 work 数组封装为一个不压缩的 NPZ；失败行保留为 NaN 并由状态掩码排除。
    def finalize(self) -> dict[str, object]:
        self.flush()
        status = np.asarray(self.status)
        pending = int(np.count_nonzero(status == _STATUS_PENDING))
        if pending:
            raise RuntimeError(f"{pending} records are still pending in {self.split}; cannot finalize labels.")
        converged_mask = status == _STATUS_CONVERGED
        filters = np.asarray(self.filters, dtype=np.float32).copy()
        filters[~converged_mask] = np.nan
        temporary = self.final_path.with_name(self.final_path.name + ".tmp")
        with temporary.open("wb") as handle:
            np.savez(
                handle,
                format_version=np.asarray(1, dtype=np.int32),
                split=np.asarray(self.split),
                record_ids=np.asarray(self.record_ids, dtype=str),
                sample_ids=np.asarray(self.sample_ids, dtype=str),
                environment_ids=np.asarray(self.environment_ids, dtype=str),
                final_filters=filters,
                converged_mask=converged_mask,
                status_codes=status.copy(),
                failure_codes=np.asarray(self.failure_code).copy(),
                actual_repeats=np.asarray(self.actual_repeats).copy(),
                coefficient_delta=np.asarray(self.coefficient_delta).copy(),
                final_period_mse=np.asarray(self.final_mse).copy(),
                initial_period_mse=np.asarray(self.initial_mse).copy(),
                control_peak_abs=np.asarray(self.control_peak).copy(),
                original_clip_residual_mse=np.asarray(self.original_residual_mse).copy(),
                original_clip_disturbance_mse=np.asarray(self.original_disturbance_mse).copy(),
            )
        temporary.replace(self.final_path)
        return {
            "path": str(self.final_path),
            "sha256": sha256(self.final_path),
            "records": self.count,
            "converged": int(np.count_nonzero(converged_mask)),
            "not_converged": int(np.count_nonzero(status == _STATUS_NOT_CONVERGED)),
            "errors": int(np.count_nonzero(status == _STATUS_ERROR)),
        }

    # 汇总当前状态，供构建结束时写入 summary.json。
    def summary(self) -> dict[str, object]:
        status = np.asarray(self.status)
        converged = status == _STATUS_CONVERGED
        repeats = np.asarray(self.actual_repeats)[converged]
        relative_residual = (
            np.asarray(self.original_residual_mse)[converged]
            / np.maximum(np.asarray(self.original_disturbance_mse)[converged], 1e-30)
        )
        return {
            "split": self.split,
            "records": self.count,
            "converged": int(np.count_nonzero(converged)),
            "not_converged": int(np.count_nonzero(status == _STATUS_NOT_CONVERGED)),
            "errors": int(np.count_nonzero(status == _STATUS_ERROR)),
            "pending": int(np.count_nonzero(status == _STATUS_PENDING)),
            "convergence_rate": float(np.mean(converged)) if self.count else 0.0,
            "mean_actual_repeats": float(np.mean(repeats)) if repeats.size else None,
            "maximum_actual_repeats": int(np.max(repeats)) if repeats.size else None,
            "mean_relative_residual_mse": (
                float(np.mean(relative_residual)) if relative_residual.size else None
            ),
        }


# 读取最终单文件标签并执行基本的形状、顺序和掩码验证。
def load_fx_nlms_labels(path, *, verify_finite: bool = True) -> dict[str, np.ndarray]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"FxNLMS label file does not exist: {source}")
    with np.load(source, allow_pickle=False) as archive:
        required = {
            "record_ids",
            "final_filters",
            "converged_mask",
            "status_codes",
            "actual_repeats",
        }
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"FxNLMS label file is missing arrays: {sorted(missing)}")
        labels = {key: np.asarray(archive[key]) for key in archive.files}
    if int(labels.get("format_version", -1)) != 1:
        raise ValueError("Unsupported FxNLMS label file format version.")
    if labels["final_filters"].ndim != 2:
        raise ValueError("final_filters must have shape [N, taps].")
    count, taps = labels["final_filters"].shape
    if count != len(labels["record_ids"]) or len(set(labels["record_ids"].tolist())) != count:
        raise ValueError("record_ids must be unique and match the final_filters row count.")
    if count != len(labels["converged_mask"]) or count != len(labels["status_codes"]):
        raise ValueError("Label status arrays must match the final_filters row count.")
    # 布尔掩码与状态必须完全一致，避免将失败行或整数索引误当成有效标签。
    mask, status = labels["converged_mask"], labels["status_codes"]
    if mask.shape != (count,) or mask.dtype != np.bool_ or status.shape != (count,):
        raise ValueError("Label mask must be boolean and status arrays must be one-dimensional.")
    if not np.isin(status, [0, 1, 2, 3]).all() or not np.array_equal(mask, status == _STATUS_CONVERGED):
        raise ValueError("Label convergence mask and status codes disagree.")
    if taps <= 0:
        raise ValueError("final_filters must contain at least one tap.")
    if verify_finite and not np.isfinite(labels["final_filters"][labels["converged_mask"]]).all():
        raise ValueError("Every converged label row must contain finite filter coefficients.")
    return labels
