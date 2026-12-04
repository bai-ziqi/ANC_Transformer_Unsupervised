"""FxNLMS 标签配置、单文件存储和断点状态的接口测试。"""
from __future__ import annotations

import numpy as np
import pytest

from data.fx_nlms_config import load_fx_nlms_configuration
from data.fx_nlms_labels import (
    FxNlmsLabelWorkStore,
    RecordLabelResult,
    load_fx_nlms_labels,
)


# 构造与真实 manifest 结构一致的最小记录列表。
def _records():
    return [
        {
            "record_id": "record-a",
            "sample_id": "train/a.wav",
            "environment_id": "path_1",
        },
        {
            "record_id": "record-b",
            "sample_id": "train/b.wav",
            "environment_id": "path_1",
        },
    ]


# 构造可直接写入 work 存储的单条算法结果。
def _result(record_id: str, value: float):
    return {
        "record_id": record_id,
        "environment_id": "path_1",
        "converged": True,
        "failure_reason": "",
        "actual_repeats": 4,
        "coefficient_delta": 1e-5,
        "final_period_mse": 2e-4,
        "initial_period_mse": 3e-4,
        "control_peak_abs": 0.5,
        "original_clip_residual_mse": 1e-4,
        "original_clip_disturbance_mse": 2e-4,
        "final_filter": np.full(4, value, dtype=np.float64),
    }


def test_default_fx_nlms_configuration_loads():
    cfg = load_fx_nlms_configuration()
    assert cfg["fx_nlms"]["initial_filter"] == "zero"
    assert cfg["fx_nlms"]["input_extension"] == "repeat_original_clip"
    assert cfg["labeling"]["label_format_version"] == 1
    assert cfg["filter_length"] == 1024


def test_single_file_labels_round_trip_and_resume_state(tmp_path):
    signature = {"config": "test", "count": 2}
    store = FxNlmsLabelWorkStore(
        tmp_path,
        "train",
        _records(),
        filter_length=4,
        signature=signature,
        overwrite=False,
    )
    assert store.pending_indices(retry_failed=False) == [0, 1]
    store.write_result(RecordLabelResult(0, "record-a", _result("record-a", 0.25), 1, ""))
    store.write_result(RecordLabelResult(1, "record-b", _result("record-b", 0.5), 1, ""))
    assert store.pending_indices(retry_failed=False) == []

    artifact = store.finalize()
    labels = load_fx_nlms_labels(artifact["path"])
    assert labels["final_filters"].shape == (2, 4)
    assert labels["converged_mask"].tolist() == [True, True]
    np.testing.assert_allclose(labels["final_filters"][0], np.full(4, 0.25, dtype=np.float32))

    reopened = FxNlmsLabelWorkStore(
        tmp_path,
        "train",
        _records(),
        filter_length=4,
        signature=signature,
        overwrite=False,
    )
    assert reopened.pending_indices(retry_failed=False) == []


def test_nonconverged_rows_are_nan_and_excluded_by_mask(tmp_path):
    store = FxNlmsLabelWorkStore(
        tmp_path,
        "train",
        _records(),
        filter_length=4,
        signature={"config": "failed"},
        overwrite=False,
    )
    store.write_result(RecordLabelResult(0, "record-a", _result("record-a", 0.25), 1, ""))
    store.write_result(RecordLabelResult(1, "record-b", None, 2, ""))
    artifact = store.finalize()
    labels = load_fx_nlms_labels(artifact["path"])
    assert labels["converged_mask"].tolist() == [True, False]
    assert np.isnan(labels["final_filters"][1]).all()
    assert artifact["not_converged"] == 1


def test_work_signature_change_is_rejected(tmp_path):
    FxNlmsLabelWorkStore(
        tmp_path,
        "train",
        _records(),
        filter_length=4,
        signature={"config": "first"},
        overwrite=False,
    )
    with pytest.raises(ValueError, match="different config/manifest signature"):
        FxNlmsLabelWorkStore(
            tmp_path,
            "train",
            _records(),
            filter_length=4,
            signature={"config": "second"},
            overwrite=False,
        )
