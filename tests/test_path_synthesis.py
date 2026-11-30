"""Contracts for the frozen synthetic path-pair generator."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from data.synthesize_paths import read_mat_vector, synthesize_paths


def _source_paths():
    axis = np.arange(512, dtype=np.float64)
    primary = 0.75 * np.exp(-((axis - 255.0) / 55.0) ** 2) * np.cos(0.07 * (axis - 255.0))
    axis = np.arange(256, dtype=np.float64)
    secondary = 0.65 * np.exp(-((axis - 127.0) / 35.0) ** 2) * np.cos(0.09 * (axis - 127.0))
    return primary, secondary


@pytest.fixture
def source_files(tmp_path):
    primary, secondary = _source_paths()
    primary_file = tmp_path / "Primary_path.mat"
    secondary_file = tmp_path / "Secondary_path.mat"
    savemat(primary_file, {"P": primary, "fs": 16000}, format="5")
    savemat(secondary_file, {"S": secondary, "fs": 16000}, format="5")
    return primary_file, secondary_file, primary, secondary


def test_generator_is_deterministic_and_preserves_mat_keys(source_files, tmp_path):
    primary_file, secondary_file, primary, secondary = source_files
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    first = synthesize_paths(primary_path=primary_file, secondary_path=secondary_file,
                             output_dir=first_dir, seed=2027)
    second = synthesize_paths(primary_path=primary_file, secondary_path=secondary_file,
                              output_dir=second_dir, seed=2027)

    p1, p_meta = read_mat_vector(first_dir / "Primary_path.mat")
    s1, s_meta = read_mat_vector(first_dir / "Secondary_path.mat")
    p2, _ = read_mat_vector(second_dir / "Primary_path.mat")
    s2, _ = read_mat_vector(second_dir / "Secondary_path.mat")
    assert p_meta["key"] == "P" and s_meta["key"] == "S"
    assert p_meta["sample_rate"] == s_meta["sample_rate"] == 16000
    assert p1.shape == (512,) and s1.shape == (256,)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(s1, s2)
    assert first["outputs"]["primary"]["sha256"] == second["outputs"]["primary"]["sha256"]
    assert first["outputs"]["secondary"]["sha256"] == second["outputs"]["secondary"]["sha256"]
    assert not np.array_equal(p1, primary)
    assert not np.array_equal(s1, secondary)
    assert np.isfinite(p1).all() and np.isfinite(s1).all()


def test_generator_records_frozen_parameters_and_diagnostics(source_files, tmp_path):
    primary_file, secondary_file, _, _ = source_files
    output = tmp_path / "path_2"
    synthesize_paths(primary_path=primary_file, secondary_path=secondary_file, output_dir=output,
                     seed=2027, perturbation_energy_db=-20.0)
    record = json.loads((output / "path_2_generation.json").read_text(encoding="utf-8"))
    diagnostics = json.loads((output / "path_2_diagnostics.json").read_text(encoding="utf-8"))
    assert record["environment_id"] == "path_2"
    assert record["seed"] == 2027
    assert record["primary_length"] == 512
    assert record["secondary_length"] == 256
    assert record["sample_rate"] == 16000
    assert record["perturbation"]["requested_energy_db"] == -20.0
    assert diagnostics["primary"]["finite"] and diagnostics["secondary"]["finite"]
    assert diagnostics["primary"]["relationship_to_source"]["difference_energy_ratio"] > 0
    assert diagnostics["secondary"]["relationship_to_source"]["difference_energy_ratio"] > 0


def test_generator_refuses_to_overwrite_frozen_outputs(source_files, tmp_path):
    primary_file, secondary_file, _, _ = source_files
    output = tmp_path / "path_2"
    synthesize_paths(primary_path=primary_file, secondary_path=secondary_file, output_dir=output)
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        synthesize_paths(primary_path=primary_file, secondary_path=secondary_file, output_dir=output)


def test_generator_rejects_wrong_path_length(source_files, tmp_path):
    primary_file, secondary_file, primary, secondary = source_files
    bad_primary = tmp_path / "bad_primary.mat"
    savemat(bad_primary, {"P": primary[:-1], "fs": 16000}, format="5")
    with pytest.raises(ValueError, match="Expected primary length"):
        synthesize_paths(primary_path=bad_primary, secondary_path=secondary_file,
                         output_dir=tmp_path / "out")


def test_generator_requires_matching_sample_rate(source_files, tmp_path):
    primary_file, secondary_file, primary, _ = source_files
    wrong_rate = tmp_path / "wrong_rate.mat"
    savemat(wrong_rate, {"P": primary, "fs": 48000}, format="5")
    with pytest.raises(ValueError, match="sample rate"):
        synthesize_paths(primary_path=wrong_rate, secondary_path=secondary_file,
                         output_dir=tmp_path / "out", sample_rate=16000)
