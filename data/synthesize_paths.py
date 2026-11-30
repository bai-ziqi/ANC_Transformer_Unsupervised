"""Create a reproducible perturbed primary/secondary path pair for an unseen-path test."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.io import loadmat, savemat
from scipy.signal import butter, correlate, sosfiltfilt


_RATE_KEYS = ("fs", "Fs", "FS", "sample_rate", "samplerate", "sampling_rate")
_BAND_LOW_HZ = 20.0
_BAND_HIGH_HZ = 7600.0


def _real_vector(value: np.ndarray, label: str) -> np.ndarray:
    value = np.asarray(value).squeeze()
    if value.ndim != 1 or value.size < 2:
        raise ValueError(f"{label} must contain exactly one vector.")
    if value.dtype.kind not in "fiu" or np.iscomplexobj(value):
        raise ValueError(f"{label} must be real numeric data.")
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"{label} contains non-finite values.")
    if np.dot(value, value) <= 0:
        raise ValueError(f"{label} has zero energy.")
    return value


def _sample_rate(values: dict, label: str) -> int | None:
    rates = []
    for key in _RATE_KEYS:
        if key not in values:
            continue
        value = np.asarray(values[key]).squeeze()
        if value.ndim or value.dtype.kind not in "fiu" or not np.isfinite(value):
            raise ValueError(f"{label}: {key} must be one finite sample rate.")
        rate = float(value)
        if rate <= 0 or not rate.is_integer():
            raise ValueError(f"{label}: {key} must be a positive integer sample rate.")
        rates.append(int(rate))
    if len(set(rates)) > 1:
        raise ValueError(f"{label} contains inconsistent sample-rate metadata.")
    return rates[0] if rates else None


def read_mat_vector(path: str | Path, key: str | None = None) -> tuple[np.ndarray, dict]:
    """Read one real vector from MAT v5 while preserving its variable key."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Path file does not exist: {path}")
    values = loadmat(path)
    selected_key = key
    if selected_key is None:
        candidates = []
        for name, candidate in values.items():
            if name.startswith("__") or name in _RATE_KEYS:
                continue
            try:
                _real_vector(candidate, name)
            except ValueError:
                continue
            candidates.append(name)
        if len(candidates) != 1:
            raise ValueError(
                f"Cannot select one vector from {path}; candidates={candidates}. "
                "Pass an explicit variable key."
            )
        selected_key = candidates[0]
    if selected_key not in values:
        raise ValueError(f"MAT variable {selected_key!r} not found in {path}.")
    vector = _real_vector(values[selected_key], str(path))
    return vector, {
        "path": str(path.resolve()),
        "key": selected_key,
        "sample_rate": _sample_rate(values, str(path)),
        "frames": int(vector.size),
        "sha256": _sha256(path),
    }


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _bandlimited_noise(rng: np.random.Generator, size: int, sample_rate: int) -> np.ndarray:
    if size < 32:
        raise ValueError("A path must contain at least 32 samples for band-limited perturbation.")
    high = min(_BAND_HIGH_HZ, 0.95 * sample_rate / 2.0)
    design = butter(4, [_BAND_LOW_HZ, high], btype="bandpass", fs=sample_rate, output="sos")
    noise = sosfiltfilt(design, rng.standard_normal(size))
    energy = float(np.dot(noise, noise))
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Band-limited perturbation has invalid energy.")
    return noise / np.sqrt(energy)


def _normalise_noise(rng: np.random.Generator, size: int, sample_rate: int) -> np.ndarray:
    noise = _bandlimited_noise(rng, size, sample_rate)
    return noise / np.sqrt(np.mean(noise**2))


def _direct_guard_mask(path: np.ndarray, guard_samples: int) -> tuple[np.ndarray, int]:
    peak = int(np.argmax(np.abs(path)))
    mask = np.ones(path.size, dtype=bool)
    first = max(0, peak - guard_samples)
    stop = min(path.size, peak + guard_samples + 1)
    mask[first:stop] = False
    if not mask.any():
        raise ValueError("Direct-arrival guard consumes the entire path.")
    return mask, peak


def _scaled_perturbation(path: np.ndarray, noise: np.ndarray, mask: np.ndarray,
                         perturbation_energy_db: float) -> tuple[np.ndarray, float]:
    noise = noise * mask
    current_energy = float(np.dot(noise, noise))
    if current_energy <= 0:
        raise ValueError("Perturbation vanished after applying the direct-arrival guard.")
    desired_ratio = 10.0 ** (perturbation_energy_db / 10.0)
    desired_energy = desired_ratio * float(np.dot(path, path))
    noise *= np.sqrt(desired_energy / current_energy)
    achieved_ratio = float(np.dot(noise, noise) / np.dot(path, path))
    achieved_db = 10.0 * np.log10(max(achieved_ratio, np.finfo(np.float64).tiny))
    return noise, achieved_db


def _relationship(reference: np.ndarray, candidate: np.ndarray) -> dict:
    ref_power = float(np.dot(reference, reference))
    cand_power = float(np.dot(candidate, candidate))
    corr = float(np.dot(reference, candidate) / np.sqrt(ref_power * cand_power))
    cross = correlate(candidate, reference, mode="full", method="fft")
    index = int(np.argmax(np.abs(cross)))
    lag = index - (len(reference) - 1)
    normalised_peak = float(np.abs(cross[index]) / np.sqrt(ref_power * cand_power))
    delta = candidate - reference
    return {
        "zero_lag_correlation": corr,
        "maximum_abs_normalised_cross_correlation": normalised_peak,
        "best_lag_samples": lag,
        "difference_energy_ratio": float(np.dot(delta, delta) / ref_power),
        "energy_ratio": cand_power / ref_power,
        "rms_ratio": float(np.sqrt(cand_power / ref_power)),
    }


def _path_diagnostics(reference: np.ndarray, candidate: np.ndarray,
                      peak_index: int, perturbation_energy_db: float) -> dict:
    return {
        "length": int(candidate.size),
        "finite": bool(np.isfinite(candidate).all()),
        "energy": float(np.dot(candidate, candidate)),
        "peak_abs": float(np.abs(candidate).max()),
        "peak_index": int(np.argmax(np.abs(candidate))),
        "source_peak_index": int(np.argmax(np.abs(reference))),
        "guarded_source_peak_index": int(peak_index),
        "requested_perturbation_energy_db": float(perturbation_energy_db),
        "relationship_to_source": _relationship(reference, candidate),
    }


def _resolve_from_config(config_path: Path, source_environment: str) -> tuple[str, str, str | None, str | None]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    environments = cfg.get("environments", [])
    environment = next((item for item in environments if item.get("id") == source_environment), None)
    if environment is None:
        raise ValueError(f"Environment {source_environment!r} not found in {config_path}.")
    base = config_path.resolve().parent
    primary = (base / environment["primary_file"]).resolve()
    secondary = (base / environment["secondary_file"]).resolve()
    return str(primary), str(secondary), environment.get("primary_key"), environment.get("secondary_key")


def _resolve_inputs(args: argparse.Namespace) -> tuple[str, str, str | None, str | None]:
    if bool(args.primary) != bool(args.secondary):
        raise ValueError("--primary and --secondary must be supplied together.")
    if args.primary:
        return args.primary, args.secondary, args.primary_key, args.secondary_key
    path1_dir = os.environ.get("SFANC_PATH1_DIR")
    if path1_dir:
        root = Path(path1_dir)
        return (str(root / "Primary_path.mat"), str(root / "Secondary_path.mat"),
                args.primary_key, args.secondary_key)
    return _resolve_from_config(Path(args.config), args.source_environment)


def synthesize_paths(*, primary_path: str | Path, secondary_path: str | Path,
                     output_dir: str | Path, source_environment: str = "path_1",
                     environment_id: str = "path_2", seed: int = 2027,
                     perturbation_energy_db: float = -20.0, sample_rate: int = 16000,
                     guard_seconds: float = 0.0005,
                     shared_perturbation_fraction: float = 0.25,
                     primary_key: str | None = None, secondary_key: str | None = None,
                     overwrite: bool = False) -> dict:
    """Create and save a perturbed path pair plus a frozen generation record."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    for name, value in (("perturbation_energy_db", perturbation_energy_db),
                        ("guard_seconds", guard_seconds),
                        ("shared_perturbation_fraction", shared_perturbation_fraction)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite.")
    if not 0 < shared_perturbation_fraction < 1:
        raise ValueError("shared_perturbation_fraction must be in (0, 1).")
    if guard_seconds < 0:
        raise ValueError("guard_seconds must be nonnegative.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")

    primary, p_info = read_mat_vector(primary_path, primary_key)
    secondary, s_info = read_mat_vector(secondary_path, secondary_key)
    for label, info in (("primary", p_info), ("secondary", s_info)):
        if info["sample_rate"] is not None and info["sample_rate"] != sample_rate:
            raise ValueError(
                f"{label} metadata sample rate {info['sample_rate']} != requested {sample_rate}."
            )
    if primary.size != 512 or secondary.size != 256:
        raise ValueError(
            f"Expected primary length 512 and secondary length 256; got {primary.size} and {secondary.size}."
        )

    guard_samples = int(round(guard_seconds * sample_rate))
    p_mask, p_peak = _direct_guard_mask(primary, guard_samples)
    s_mask, s_peak = _direct_guard_mask(secondary, guard_samples)
    common_length = max(primary.size, secondary.size)
    common_seed, p_seed, s_seed = np.random.SeedSequence(seed).spawn(3)
    common_noise = _normalise_noise(np.random.default_rng(common_seed), common_length, sample_rate)
    p_private = _normalise_noise(np.random.default_rng(p_seed), primary.size, sample_rate)
    s_private = _normalise_noise(np.random.default_rng(s_seed), secondary.size, sample_rate)
    common = common_noise[:primary.size]
    common /= np.sqrt(np.mean(common**2))
    mixed_p = (shared_perturbation_fraction * common
               + np.sqrt(1.0 - shared_perturbation_fraction**2) * p_private)
    common = common_noise[:secondary.size]
    common /= np.sqrt(np.mean(common**2))
    mixed_s = (shared_perturbation_fraction * common
               + np.sqrt(1.0 - shared_perturbation_fraction**2) * s_private)
    p_noise, p_actual_db = _scaled_perturbation(primary, mixed_p, p_mask, perturbation_energy_db)
    s_noise, s_actual_db = _scaled_perturbation(secondary, mixed_s, s_mask, perturbation_energy_db)
    primary_2 = primary + p_noise
    secondary_2 = secondary + s_noise

    old_pair_energy = float(np.dot(primary, primary) + np.dot(secondary, secondary))
    new_pair_energy = float(np.dot(primary_2, primary_2) + np.dot(secondary_2, secondary_2))
    pair_scale = float(np.sqrt(old_pair_energy / new_pair_energy))
    primary_2 *= pair_scale
    secondary_2 *= pair_scale

    if not (np.isfinite(primary_2).all() and np.isfinite(secondary_2).all()):
        raise ValueError("Generated paths contain non-finite samples.")
    if np.array_equal(primary_2, primary) or np.array_equal(secondary_2, secondary):
        raise ValueError("Generated paths are identical to their sources.")

    output = Path(output_dir)
    primary_output = output / "Primary_path.mat"
    secondary_output = output / "Secondary_path.mat"
    record_output = output / f"{environment_id}_generation.json"
    diagnostics_output = output / f"{environment_id}_diagnostics.json"
    targets = (primary_output, secondary_output, record_output, diagnostics_output)
    existing = [str(path) for path in targets if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite frozen path outputs: " + ", ".join(existing) + ". "
            "Pass --overwrite only after deliberately reopening the protocol."
        )
    output.mkdir(parents=True, exist_ok=True)

    primary_temp = primary_output.with_name(primary_output.name + ".tmp")
    secondary_temp = secondary_output.with_name(secondary_output.name + ".tmp")
    savemat(primary_temp, {p_info["key"]: primary_2, "fs": sample_rate}, format="5")
    savemat(secondary_temp, {s_info["key"]: secondary_2, "fs": sample_rate}, format="5")
    primary_temp.replace(primary_output)
    secondary_temp.replace(secondary_output)

    diagnostics = {
        "environment_id": environment_id,
        "primary": _path_diagnostics(primary, primary_2, p_peak, perturbation_energy_db),
        "secondary": _path_diagnostics(secondary, secondary_2, s_peak, perturbation_energy_db),
        "pair_energy_scale": pair_scale,
        "pair_energy_ratio_after_scaling": float(
            (np.dot(primary_2, primary_2) + np.dot(secondary_2, secondary_2)) / old_pair_energy
        ),
    }
    record = {
        "format_version": 1,
        "environment_id": environment_id,
        "source_environment": source_environment,
        "seed": seed,
        "primary_length": int(primary.size),
        "secondary_length": int(secondary.size),
        "sample_rate": sample_rate,
        "perturbation": {
            "method": "smoothed_bandlimited_additive_noise_with_direct_peak_guard",
            "requested_energy_db": float(perturbation_energy_db),
            "primary_achieved_energy_db_before_global_scale": float(p_actual_db),
            "secondary_achieved_energy_db_before_global_scale": float(s_actual_db),
            "band_low_hz": _BAND_LOW_HZ,
            "band_high_hz": _BAND_HIGH_HZ,
            "guard_seconds": float(guard_seconds),
            "guard_samples": guard_samples,
            "shared_perturbation_fraction": float(shared_perturbation_fraction),
            "joint_power_scale": pair_scale,
        },
        "inputs": {
            "primary": p_info,
            "secondary": s_info,
        },
        "outputs": {
            "primary": {
                "path": str(primary_output.resolve()), "key": p_info["key"],
                "sha256": _sha256(primary_output),
            },
            "secondary": {
                "path": str(secondary_output.resolve()), "key": s_info["key"],
                "sha256": _sha256(secondary_output),
            },
        },
        "diagnostics_file": str(diagnostics_output.resolve()),
        "freeze_note": "Parameters and outputs are final once this record is used for evaluation.",
    }
    diagnostics_temp = diagnostics_output.with_name(diagnostics_output.name + ".tmp")
    record_temp = record_output.with_name(record_output.name + ".tmp")
    diagnostics_temp.write_text(
        json.dumps(diagnostics, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    record_temp.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    diagnostics_temp.replace(diagnostics_output)
    record_temp.replace(record_output)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", help="Path to the source primary MAT file.")
    parser.add_argument("--secondary", help="Path to the source secondary MAT file.")
    parser.add_argument("--primary-key", help="Primary MAT variable key; inferred when unique.")
    parser.add_argument("--secondary-key", help="Secondary MAT variable key; inferred when unique.")
    parser.add_argument("--config", default="config.sfanc.yaml",
                        help="Fallback config used to locate the source environment.")
    parser.add_argument("--source-environment", default="path_1")
    parser.add_argument("--environment-id", default="path_2")
    parser.add_argument("--output-dir", default="data/path_2")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--perturbation-db", type=float, default=-20.0,
                        help="Requested perturbation energy relative to each source path in dB.")
    parser.add_argument("--guard-seconds", type=float, default=0.0005)
    parser.add_argument("--shared-perturbation-fraction", type=float, default=0.25)
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing frozen output set.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary, secondary, primary_key, secondary_key = _resolve_inputs(args)
    record = synthesize_paths(
        primary_path=primary,
        secondary_path=secondary,
        output_dir=args.output_dir,
        source_environment=args.source_environment,
        environment_id=args.environment_id,
        seed=args.seed,
        perturbation_energy_db=args.perturbation_db,
        sample_rate=args.sample_rate,
        guard_seconds=args.guard_seconds,
        shared_perturbation_fraction=args.shared_perturbation_fraction,
        primary_key=primary_key,
        secondary_key=secondary_key,
        overwrite=args.overwrite,
    )
    outputs = record["outputs"]
    print(f"Saved {args.environment_id}: {outputs['primary']['path']}")
    print(f"Saved {args.environment_id}: {outputs['secondary']['path']}")
    print(f"Generation record: {Path(args.output_dir) / f'{args.environment_id}_generation.json'}")


if __name__ == "__main__":
    main()
