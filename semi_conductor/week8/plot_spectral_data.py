"""Plot LED emission spectra from a folder of spectrometer files.
 
Files are named like "20ma_spectra_100.txt": the first number is the LED
current in mA and the second is the integration time. Each file has two
columns, wavelength and counts.
"""
 
from __future__ import annotations
 
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
 
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.constants import Boltzmann, elementary_charge
from scipy.optimize import curve_fit
 
DEFAULT_PATTERN = r"(\d+)ma_spectral_(\d+)\.txt"
K_B_EV = Boltzmann / elementary_charge
HC_EV_NM = 1239.841984
 
 
@dataclass
class Spectrum:
    """One raw spectrum."""
    current: int
    time_step: int
    wavelength: np.ndarray
    counts: np.ndarray
 
 
def read_two_columns(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read wavelength and counts, ignoring any line that isn't two numbers.
 
    Unlike np.loadtxt this copes with headers, footers or odd extra rows in
    the file. Prints a message if any non-empty lines were dropped.
    """
    wavelength, counts, dropped = [], [], 0
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            try:
                if len(parts) != 2:
                    raise ValueError
                w, c = float(parts[0]), float(parts[1])
            except ValueError:
                dropped += 1
                continue
            wavelength.append(w)
            counts.append(c)
 
    if dropped:
        print(f"{os.path.basename(path)}: ignored {dropped} lines that "
              "weren't two numbers")
    return np.array(wavelength), np.array(counts)
 
 
def load_spectrum(path: str, current: int, time_step: int,
                  wl_range: Optional[tuple[float, float]] = None) -> Spectrum:
    """Read one file and optionally cut it to wl_range (nm)."""
    wavelength, counts = read_two_columns(path)
 
    if wl_range is not None:
        mask = (wavelength >= wl_range[0]) & (wavelength <= wl_range[1])
        wavelength, counts = wavelength[mask], counts[mask]
 
    return Spectrum(current, time_step, wavelength, counts)
 
 
def load_spectra(folder: str, pattern: str = DEFAULT_PATTERN,
                 wl_range: Optional[tuple[float, float]] = None) -> list[Spectrum]:
    """Load every file in folder whose name matches pattern.
 
    The pattern needs two groups: current first, then time step. Files that
    don't match are ignored and files that can't be read are skipped with a
    message. Result is sorted by current.
    """
    spectra = []
    for name in os.listdir(folder):
        match = re.search(pattern, name)
        if not match:
            continue
        current, time_step = int(match.group(1)), int(match.group(2))
        try:
            spectra.append(load_spectrum(os.path.join(folder, name),
                                         current, time_step, wl_range))
        except Exception as e:
            print(f"Skipping {name}, couldn't read data: {e}")
 
    return sorted(spectra, key=lambda s: s.current)
 
 
def plot_spectra(spectra: list[Spectrum], led_name: str = "red LED",
                 wl_range: Optional[tuple[float, float]] = None,
                 temperature_label: Optional[str] = None,
                 ) -> Figure:
    """Plot counts per millisecond against wavelength for each current."""
    fig, ax = plt.subplots(figsize=(10, 6))
 
    for s in spectra:
        ax.plot(
            s.wavelength,
            s.counts / s.time_step,
            label=f"{s.current}mA",
            linewidth=1.5,
        )
 
    title = f"Emission spectra for {led_name}"
    if temperature_label is not None:
        title += f" at {temperature_label}"
    if wl_range is not None:
        title += f" ({wl_range[0]:g}nm-{wl_range[1]:g}nm)"
        ax.set_xlim(*wl_range)
 
    ax.set_xlabel("Wavelength / nm")
    ax.set_ylabel("Counts per ms")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig
 
 
def run_analysis(folder: str, pattern: str = DEFAULT_PATTERN,
                 wl_range: Optional[tuple[float, float]] = None,
                 led_name: str = "red LED", show: bool = True,
                 save_path: Optional[str] = None,
                 temperature_label: Optional[str] = None) -> Figure:
    """Load spectra from folder and plot them. Returns the figure."""
    spectra = load_spectra(folder, pattern, wl_range)
    if not spectra:
        raise RuntimeError(
            f"No spectrum files matching {pattern!r} were found in {folder}"
        )

    fig = plot_spectra(spectra, led_name, wl_range, temperature_label)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved spectral plot to {Path(save_path).resolve()}")

    if show:
        plt.show()
    return fig


#at a constant current of 1.2mA, we took the spectrum as a function of temperature in spectral_vary_t


def varshni_energy(
    temperature_k: np.ndarray,
    energy_0_ev: float,
    alpha_ev_per_k: float,
    beta_k: float,
) -> np.ndarray:
    """Varshni model for a transition energy, Eg(T)=Eg(0)-alpha*T^2/(T+beta)."""
    return energy_0_ev - alpha_ev_per_k * temperature_k**2 / (
        temperature_k + beta_k
    )


def thermal_quenching_intensity(
    temperature_k: np.ndarray,
    intensity_0: float,
    quenching_factor: float,
    activation_energy_ev: float,
) -> np.ndarray:
    """Single-channel thermal-quenching model for integrated EL intensity."""
    return intensity_0 / (
        1
        + quenching_factor
        * np.exp(-activation_energy_ev / (K_B_EV * temperature_k))
    )


def spectral_metrics(
    wavelength_nm: np.ndarray,
    counts_per_ms: np.ndarray,
    wavelength_uncertainty_nm: float = 1.0,
) -> dict[str, float]:
    """Return baseline-corrected integrated intensity, peak energy and FWHM."""
    if not np.isfinite(wavelength_uncertainty_nm) or wavelength_uncertainty_nm < 0:
        raise ValueError("Wavelength uncertainty must be finite and non-negative.")
    valid = np.isfinite(wavelength_nm) & np.isfinite(counts_per_ms)
    wavelength_nm = wavelength_nm[valid]
    counts_per_ms = counts_per_ms[valid]
    if wavelength_nm.size < 3:
        raise ValueError("A spectrum needs at least three finite samples.")

    baseline = float(np.percentile(counts_per_ms, 10))
    signal = np.maximum(counts_per_ms - baseline, 0)
    peak_index = int(np.argmax(signal))
    peak_wavelength_nm = float(wavelength_nm[peak_index])
    peak_height = float(signal[peak_index])
    if peak_height <= 0:
        raise ValueError("Spectrum has no positive signal above its baseline.")

    half_height = peak_height / 2
    left_indices = np.flatnonzero(signal[:peak_index] <= half_height)
    right_indices = np.flatnonzero(signal[peak_index + 1:] <= half_height)
    fwhm_nm = float("nan")
    if left_indices.size and right_indices.size:
        left = int(left_indices[-1])
        right = peak_index + 1 + int(right_indices[0])
        left_crossing = np.interp(
            half_height,
            [signal[left], signal[left + 1]],
            [wavelength_nm[left], wavelength_nm[left + 1]],
        )
        right_crossing = np.interp(
            half_height,
            [signal[right], signal[right - 1]],
            [wavelength_nm[right], wavelength_nm[right - 1]],
        )
        fwhm_nm = float(right_crossing - left_crossing)

    return {
        "integrated_intensity": float(np.trapezoid(signal, wavelength_nm)),
        "peak_wavelength_nm": peak_wavelength_nm,
        "peak_energy_eV": HC_EV_NM / peak_wavelength_nm,
        "fwhm_nm": fwhm_nm,
        "fwhm_uncertainty_nm": (
            float(np.sqrt(2) * wavelength_uncertainty_nm)
            if np.isfinite(fwhm_nm)
            else float("nan")
        ),
    }


def _derived_save_path(save_path: str | os.PathLike[str], suffix: str) -> Path:
    path = Path(save_path)
    return path.with_name(f"{path.stem}_{suffix}{path.suffix}")


def plot_spectral_vary_t(
    folder: str | os.PathLike[str],
    wl_range: Optional[tuple[float, float]] = (800, 1000),
    led_name: str = "Unknown LED",
    show: bool = True,
    save_path: Optional[str | os.PathLike[str]] = None,
    temperature_uncertainty_k: Optional[float] = None,
) -> tuple[Figure, Figure, dict[str, object]]:
    """Analyze the fixed-current temperature sweep and its thermal trends.

    Temperatures are parsed from filenames in hundredths of a kelvin. The
    default dataset is described as 1.2 mA in the lab notes; actual temperature
    uncertainty is not inferred from filenames and can be supplied explicitly.
    """
    if temperature_uncertainty_k is not None and temperature_uncertainty_k < 0:
        raise ValueError("temperature_uncertainty_k must not be negative.")

    temperature_pattern = r"(\d+)_spectral_(\d+)\.txt"
    spectra: list[Spectrum] = []

    for name in sorted(os.listdir(folder)):
        match = re.search(temperature_pattern, name)
        if not match:
            continue

        temperature_hundredths_k = int(match.group(1))
        time_step = int(match.group(2))
        if time_step <= 0:
            continue

        wavelength, counts = read_two_columns(os.path.join(folder, name))
        if wl_range is not None:
            mask = (wavelength >= wl_range[0]) & (wavelength <= wl_range[1])
            wavelength = wavelength[mask]
            counts = counts[mask]

        spectrum = Spectrum(
            current=temperature_hundredths_k,
            time_step=time_step,
            wavelength=wavelength,
            counts=counts,
        )
        spectra.append(spectrum)

    spectra.sort(key=lambda spectrum: spectrum.current)
    if not spectra:
        raise RuntimeError(
            f"No temperature spectrum files were found in {folder}"
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    temperatures_k: list[float] = []
    peak_wavelengths_nm: list[float] = []
    peak_energies_ev: list[float] = []
    peak_energy_uncertainties_ev: list[tuple[float, float]] = []
    integrated_intensities: list[float] = []
    fwhm_nm: list[float] = []
    fwhm_uncertainties_nm: list[float] = []
    wavelength_uncertainty_nm = 1.0

    for spectrum in spectra:
        temperature_k = spectrum.current / 100
        counts_per_ms = spectrum.counts / spectrum.time_step
        ax.plot(
            spectrum.wavelength,
            counts_per_ms,
            label=f"{temperature_k:.2f} K",
            linewidth=1.5,
        )
        metrics = spectral_metrics(
            spectrum.wavelength,
            counts_per_ms,
            wavelength_uncertainty_nm=wavelength_uncertainty_nm,
        )
        temperatures_k.append(temperature_k)
        peak_wavelengths_nm.append(metrics["peak_wavelength_nm"])
        peak_energies_ev.append(metrics["peak_energy_eV"])
        peak_wavelength_nm = metrics["peak_wavelength_nm"]
        peak_energy_ev = metrics["peak_energy_eV"]
        peak_energy_uncertainties_ev.append(
            (
                peak_energy_ev
                - HC_EV_NM / (peak_wavelength_nm + wavelength_uncertainty_nm),
                HC_EV_NM / (peak_wavelength_nm - wavelength_uncertainty_nm)
                - peak_energy_ev,
            )
        )
        integrated_intensities.append(metrics["integrated_intensity"])
        fwhm_nm.append(metrics["fwhm_nm"])
        fwhm_uncertainties_nm.append(metrics["fwhm_uncertainty_nm"])

    ax.set_xlabel("Wavelength / nm")
    ax.set_ylabel("Counts per ms")
    ax.set_title(f"Emission spectra for {led_name} at nominally 1.2 mA")
    if wl_range is not None:
        ax.set_xlim(*wl_range)
    ax.legend(title="Temperature")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved temperature spectral plot to {Path(save_path).resolve()}")

    temperature_array = np.asarray(temperatures_k, dtype=float)
    energy_array = np.asarray(peak_energies_ev, dtype=float)
    energy_uncertainty_array = np.asarray(
        peak_energy_uncertainties_ev, dtype=float
    ).T
    intensity_array = np.asarray(integrated_intensities, dtype=float)
    fwhm_array = np.asarray(fwhm_nm, dtype=float)
    fwhm_uncertainty_array = np.asarray(fwhm_uncertainties_nm, dtype=float)

    varshni_fit_count = 8
    if temperature_array.size < varshni_fit_count:
        raise RuntimeError(
            f"The Varshni fit requires at least {varshni_fit_count} temperature points."
        )
    varshni_fit_temperature = temperature_array[-varshni_fit_count:]
    varshni_fit_energy = energy_array[-varshni_fit_count:]
    varshni_beta_lower_bound = 1.0
    varshni_beta_upper_bound = 170
    varshni_beta_initial = (
        varshni_beta_lower_bound + varshni_beta_upper_bound
    ) / 2
    varshni_alpha_fixed = 3.63e-4

    def varshni_energy_fixed_alpha(
        temperature_k: np.ndarray,
        energy_0_ev: float,
        beta_k: float,
    ) -> np.ndarray:
        return varshni_energy(
            temperature_k, energy_0_ev, varshni_alpha_fixed, beta_k
        )

    fitted_params, fitted_covariance = curve_fit(
        varshni_energy_fixed_alpha,
        varshni_fit_temperature,
        varshni_fit_energy,
        p0=[
            float(np.max(varshni_fit_energy) + 0.01),
            varshni_beta_initial,
        ],
        bounds=(
            [
                float(np.min(varshni_fit_energy) - 0.2),
                varshni_beta_lower_bound,
            ],
            [
                float(np.max(varshni_fit_energy) + 0.5),
                varshni_beta_upper_bound,
            ],
        ),
        maxfev=100000,
    )
    varshni_params = np.array(
        [fitted_params[0], varshni_alpha_fixed, fitted_params[1]]
    )
    varshni_covariance = np.zeros((3, 3))
    varshni_covariance[np.ix_([0, 2], [0, 2])] = fitted_covariance
    varshni_errors = np.sqrt(np.maximum(np.diag(varshni_covariance), 0))
    varshni_beta_at_lower_bound = bool(
        np.isclose(
            varshni_params[2],
            varshni_beta_lower_bound,
            rtol=1e-3,
            atol=1e-3,
        )
    )
    varshni_beta_at_upper_bound = bool(
        np.isclose(varshni_params[2], varshni_beta_upper_bound, rtol=1e-4)
    )
    varshni_beta_at_bound = (
        varshni_beta_at_lower_bound or varshni_beta_at_upper_bound
    )
    varshni_rms_residual = float(
        np.sqrt(
            np.mean(
                (
                    varshni_fit_energy
                    - varshni_energy(varshni_fit_temperature, *varshni_params)
                )
                ** 2
            )
        )
    )
    if varshni_beta_at_bound:
        print(
            "Warning: Varshni beta reached a fit bound; "
            "treat the fitted parameters as poorly constrained."
        )
    varshni_e0_uncertainty = float(varshni_errors[0])
    varshni_free_params, varshni_free_covariance = curve_fit(
        varshni_energy,
        varshni_fit_temperature,
        varshni_fit_energy,
        p0=[
            float(np.max(varshni_fit_energy) + 0.01),
            varshni_alpha_fixed,
            varshni_beta_initial,
        ],
        bounds=(
            [
                float(np.min(varshni_fit_energy) - 0.2),
                0.0,
                varshni_beta_lower_bound,
            ],
            [
                float(np.max(varshni_fit_energy) + 0.5),
                0.01,
                varshni_beta_upper_bound,
            ],
        ),
        maxfev=100000,
    )
    varshni_free_errors = np.sqrt(
        np.maximum(np.diag(varshni_free_covariance), 0)
    )
    varshni_free_e0_uncertainty = float(varshni_free_errors[0])
    varshni_free_beta_at_bound = bool(
        np.isclose(
            varshni_free_params[2],
            varshni_beta_lower_bound,
            rtol=1e-3,
            atol=1e-3,
        )
        or np.isclose(
            varshni_free_params[2],
            varshni_beta_upper_bound,
            rtol=1e-4,
        )
    )
    varshni_free_rms_residual = float(
        np.sqrt(
            np.mean(
                (
                    varshni_fit_energy
                    - varshni_energy(
                        varshni_fit_temperature, *varshni_free_params
                    )
                )
                ** 2
            )
        )
    )
    if varshni_free_beta_at_bound:
        print(
            "Warning: free-alpha Varshni beta reached a fit bound; "
            "treat the fitted parameters as poorly constrained."
        )
    print(
        f"Fixed-alpha Varshni fit: E0={varshni_params[0]:.6f} +/- "
        f"{varshni_e0_uncertainty:.6f} eV, "
        f"alpha={varshni_alpha_fixed:.6g} eV/K (fixed), "
        f"beta={varshni_params[2]:.3f} +/- {varshni_errors[2]:.3f} K"
    )
    print(
        f"Free-alpha Varshni fit: E0={varshni_free_params[0]:.6f} +/- "
        f"{varshni_free_e0_uncertainty:.6f} eV, "
        f"alpha={varshni_free_params[1]:.6g} +/- "
        f"{varshni_free_errors[1]:.2g} eV/K, "
        f"beta={varshni_free_params[2]:.3f} +/- "
        f"{varshni_free_errors[2]:.3f} K"
    )
    varshni_temp_fit = np.linspace(
        0.0,
        float(np.max(varshni_fit_temperature)),
        300,
    )

    energy_fig, energy_ax = plt.subplots(figsize=(8, 5))
    varshni_fit_energy_curve = varshni_energy(varshni_temp_fit, *varshni_params)
    varshni_fit_jacobian = np.column_stack(
        (
            np.ones_like(varshni_temp_fit),
            -(varshni_temp_fit**2) / (varshni_temp_fit + varshni_params[2]),
            varshni_params[1]
            * varshni_temp_fit**2
            / (varshni_temp_fit + varshni_params[2]) ** 2,
        )
    )
    varshni_fit_variance = np.einsum(
        "ij,jk,ik->i",
        varshni_fit_jacobian,
        varshni_covariance,
        varshni_fit_jacobian,
    )
    varshni_fit_uncertainty = np.sqrt(np.maximum(varshni_fit_variance, 0.0))
    varshni_free_energy_curve = varshni_energy(
        varshni_temp_fit, *varshni_free_params
    )
    varshni_free_jacobian = np.column_stack(
        (
            np.ones_like(varshni_temp_fit),
            -(varshni_temp_fit**2) / (varshni_temp_fit + varshni_free_params[2]),
            varshni_free_params[1]
            * varshni_temp_fit**2
            / (varshni_temp_fit + varshni_free_params[2]) ** 2,
        )
    )
    varshni_free_variance = np.einsum(
        "ij,jk,ik->i",
        varshni_free_jacobian,
        varshni_free_covariance,
        varshni_free_jacobian,
    )
    varshni_free_uncertainty = np.sqrt(
        np.maximum(varshni_free_variance, 0.0)
    )
    energy_ax.errorbar(
        temperature_array,
        energy_array,
        yerr=energy_uncertainty_array,
        xerr=temperature_uncertainty_k,
        fmt="o",
        capsize=3,
        label="Measured peaks (±1 nm wavelength uncertainty)",
        ecolor="black"
    )
    energy_ax.fill_between(
        varshni_temp_fit,
        varshni_fit_energy_curve - varshni_fit_uncertainty,
        varshni_fit_energy_curve + varshni_fit_uncertainty,
        alpha=0.2,
        label="Fixed-α fit ±1σ (approx.)",
    )
    energy_ax.fill_between(
        varshni_temp_fit,
        varshni_free_energy_curve - varshni_free_uncertainty,
        varshni_free_energy_curve + varshni_free_uncertainty,
        color="tab:orange",
        alpha=0.15,
        label="Free-α fit ±1σ (approx.)",
    )
    energy_ax.errorbar(
        0.0,
        varshni_params[0],
        yerr=varshni_e0_uncertainty,
        fmt="s",
        markersize=5,
        capsize=3,
        label="Extrapolated $E_0$ (1σ)",
    )
    energy_ax.plot(
        varshni_temp_fit,
        varshni_fit_energy_curve,
        label=(
            f"Varshni fit (last {varshni_fit_count} points): "
            f"E₀={varshni_params[0]:.4f} ± "
            f"{varshni_e0_uncertainty:.4f} eV, "
            f"α={varshni_params[1]:.2g} eV/K (fixed), "
            f"β={varshni_params[2]:.1f} K"
        ),
    )
    energy_ax.errorbar(
        0.0,
        varshni_free_params[0],
        yerr=varshni_free_e0_uncertainty,
        fmt="D",
        color="tab:purple",
        markersize=5,
        capsize=3,
        label="Free-fit extrapolated $E_0$ (1σ)",
    )
    energy_ax.plot(
        varshni_temp_fit,
        varshni_free_energy_curve,
        color="tab:orange",
        linestyle="--",
        label=(
            f"Free-α fit: E₀={varshni_free_params[0]:.4f} ± "
            f"{varshni_free_e0_uncertainty:.4f} eV, "
            f"α={varshni_free_params[1]:.2g} ± "
            f"{varshni_free_errors[1]:.1g} eV/K, "
            f"β={varshni_free_params[2]:.1f} ± "
            f"{varshni_free_errors[2]:.1f} K"
        ),
    )
    energy_ax.set_xlabel("Nominal temperature / K")
    energy_ax.set_ylabel("Peak photon energy / eV")
    energy_ax.set_title(f"Varshni fit to peak transition energy: {led_name} (fitted between 150K-295K)")
    energy_ax.grid(True, linestyle="--", alpha=0.5)
    energy_ax.legend()
    energy_fig.tight_layout()

    quench_params, quench_covariance = curve_fit(
        thermal_quenching_intensity,
        temperature_array,
        intensity_array,
        p0=[float(np.max(intensity_array)), 1e3, 0.1],
        bounds=([0.0, 0.0, 0.001], [np.inf, 1e15, 1.5]),
        maxfev=100000,
    )
    quench_errors = np.sqrt(np.maximum(np.diag(quench_covariance), 0))
    quench_residuals = intensity_array - thermal_quenching_intensity(
        temperature_array, *quench_params
    )
    quench_degrees_of_freedom = intensity_array.size - quench_params.size
    if quench_degrees_of_freedom <= 0:
        raise RuntimeError(
            "Not enough temperature points to estimate intensity residual uncertainty."
        )
    quench_residual_uncertainty = float(
        np.sqrt(
            np.sum(quench_residuals**2) / quench_degrees_of_freedom
        )
    )
    quench_temp_fit = np.linspace(
        float(np.min(temperature_array)),
        float(np.max(temperature_array)),
        300,
    )
    quench_fit_values = thermal_quenching_intensity(
        quench_temp_fit, *quench_params
    )
    quench_exp = np.exp(
        -quench_params[2] / (K_B_EV * quench_temp_fit)
    )
    quench_denominator = 1 + quench_params[1] * quench_exp
    quench_jacobian = np.column_stack(
        (
            1 / quench_denominator,
            -quench_params[0] * quench_exp / quench_denominator**2,
            quench_params[0]
            * quench_params[1]
            * quench_exp
            / (K_B_EV * quench_temp_fit * quench_denominator**2),
        )
    )
    quench_fit_variance = np.einsum(
        "ij,jk,ik->i", quench_jacobian, quench_covariance, quench_jacobian
    )
    quench_fit_uncertainty = np.sqrt(np.maximum(quench_fit_variance, 0))
    intensity_fig, intensity_ax = plt.subplots(figsize=(8, 5))
    intensity_ax.fill_between(
        quench_temp_fit,
        quench_fit_values - quench_fit_uncertainty,
        quench_fit_values + quench_fit_uncertainty,
        alpha=0.2,
        label="1σ fit-parameter uncertainty",
    )
    intensity_ax.errorbar(
        temperature_array,
        intensity_array,
        xerr=temperature_uncertainty_k,
        yerr=quench_residual_uncertainty,
        fmt="o",
        capsize=3,
        label="Integrated EL intensity (±1σ residual scatter)",
        ecolor="black",
    )
    intensity_ax.plot(
        quench_temp_fit,
        quench_fit_values,
        label=(
            f"Quenching fit: Ea={quench_params[2]:.4f} "
            f"± {quench_errors[2]:.4f} eV"
        ),
    )
    intensity_ax.set_xlabel("Nominal temperature / K")
    intensity_ax.set_ylabel("Integrated counts / ms·nm")
    intensity_ax.set_title(f"Thermal quenching for {led_name}")
    intensity_ax.grid(True, linestyle="--", alpha=0.5)
    intensity_ax.legend()
    intensity_fig.tight_layout()

    plateau_intensity = float(quench_params[0])
    arrhenius_mask = (
        (intensity_array > 0) & (intensity_array < plateau_intensity)
    )
    arrhenius_intensity = intensity_array[arrhenius_mask]
    arrhenius_x = 1 / temperature_array[arrhenius_mask]
    arrhenius_y = np.log(plateau_intensity / arrhenius_intensity - 1)
    arrhenius_y_uncertainty = np.sqrt(
        (
            quench_errors[0]
            / (plateau_intensity - arrhenius_intensity)
        )
        ** 2
        + (
            plateau_intensity
            * quench_residual_uncertainty
            / (
                arrhenius_intensity
                * (plateau_intensity - arrhenius_intensity)
            )
        )
        ** 2
    )
    arrhenius_x_uncertainty = (
        None
        if temperature_uncertainty_k is None
        else temperature_uncertainty_k
        / temperature_array[arrhenius_mask] ** 2
    )
    if arrhenius_x.size < 2:
        raise RuntimeError(
            "The fitted quenching plateau does not yield enough Arrhenius points."
        )
    arrhenius_x_sigma = (
        np.zeros_like(arrhenius_x)
        if arrhenius_x_uncertainty is None
        else arrhenius_x_uncertainty
    )
    arrhenius_coefficients = np.polyfit(
        arrhenius_x, arrhenius_y, 1, w=1 / arrhenius_y_uncertainty
    )
    for _ in range(10):
        arrhenius_effective_y_uncertainty = np.sqrt(
            arrhenius_y_uncertainty**2
            + (arrhenius_coefficients[0] * arrhenius_x_sigma) ** 2
        )
        updated_coefficients, arrhenius_covariance = np.polyfit(
            arrhenius_x,
            arrhenius_y,
            1,
            w=1 / arrhenius_effective_y_uncertainty,
            cov="unscaled",
        )
        converged = np.allclose(
            updated_coefficients,
            arrhenius_coefficients,
            rtol=1e-8,
            atol=1e-12,
        )
        arrhenius_coefficients = updated_coefficients
        if converged:
            break
    arrhenius_slope, arrhenius_intercept = arrhenius_coefficients
    arrhenius_slope_uncertainty = float(
        np.sqrt(max(arrhenius_covariance[0, 0], 0))
    )
    arrhenius_activation_energy_ev = float(-arrhenius_slope * K_B_EV)
    arrhenius_activation_energy_uncertainty_ev = float(
        K_B_EV * arrhenius_slope_uncertainty
    )
    arrhenius_fit_temperature = np.linspace(
        float(np.min(arrhenius_x)), float(np.max(arrhenius_x)), 200
    )
    arrhenius_fit_design = np.column_stack(
        (arrhenius_fit_temperature, np.ones_like(arrhenius_fit_temperature))
    )
    arrhenius_fit_uncertainty = np.sqrt(
        np.maximum(
            np.einsum(
                "ij,jk,ik->i",
                arrhenius_fit_design,
                arrhenius_covariance,
                arrhenius_fit_design,
            ),
            0,
        )
    )
    arrhenius_fig, arrhenius_ax = plt.subplots(figsize=(8, 5))
    arrhenius_ax.errorbar(
        arrhenius_x,
        arrhenius_y,
        xerr=arrhenius_x_uncertainty,
        yerr=arrhenius_y_uncertainty,
        fmt="o",
        capsize=3,
        ecolor="black",
        label="Transformed data (intensity uncertainty from fit residuals)",
    )
    arrhenius_ax.fill_between(
        arrhenius_fit_temperature,
        arrhenius_slope * arrhenius_fit_temperature
        + arrhenius_intercept
        - arrhenius_fit_uncertainty,
        arrhenius_slope * arrhenius_fit_temperature
        + arrhenius_intercept
        + arrhenius_fit_uncertainty,
        alpha=0.2,
        label="1σ weighted-fit parameter uncertainty",
    )
    arrhenius_ax.plot(
        arrhenius_fit_temperature,
        arrhenius_slope * arrhenius_fit_temperature + arrhenius_intercept,
        label=(
            f"Weighted fit: Ea={arrhenius_activation_energy_ev:.4f} "
            f"± {arrhenius_activation_energy_uncertainty_ev:.4f} eV"
        ),
    )
    arrhenius_ax.set_xlabel("1 / T / K$^{-1}$")
    arrhenius_ax.set_ylabel(r"$\ln(I_0/I - 1)$")
    arrhenius_ax.set_title(f"Arrhenius plot for thermal quenching: {led_name}")
    arrhenius_ax.grid(True, linestyle="--", alpha=0.5)
    arrhenius_ax.legend()
    arrhenius_fig.tight_layout()

    fwhm_fig, fwhm_ax = plt.subplots(figsize=(8, 5))
    fwhm_ax.errorbar(
        temperature_array,
        fwhm_array,
        xerr=temperature_uncertainty_k,
        yerr=fwhm_uncertainty_array,
        fmt="o",
        capsize=3,
        ecolor="black",
        label="Wavelength uncertainty only (1 nm per edge)",
    )
    fwhm_ax.set_xlabel("Nominal temperature / K")
    fwhm_ax.set_ylabel("Spectral FWHM / nm")
    fwhm_ax.set_ylim(30)
    fwhm_ax.set_title(f"Spectral width vs temperature: {led_name}")
    fwhm_ax.grid(True, linestyle="--", alpha=0.5)
    fwhm_ax.legend()
    fwhm_fig.tight_layout()

    log_fig, log_ax = plt.subplots(figsize=(8, 5))
    for spectrum in spectra:
        counts_per_ms = spectrum.counts / spectrum.time_step
        positive = counts_per_ms > 0
        log_ax.plot(
            HC_EV_NM / spectrum.wavelength[positive],
            counts_per_ms[positive],
            label=f"{spectrum.current / 100:.0f} K",
        )
    log_ax.set_yscale("log")
    log_ax.set_xlabel("Photon energy / eV")
    log_ax.set_ylim(1)
    log_ax.set_ylabel("Counts per ms (log scale)")
    log_ax.set_title(f"Log-scale EL spectra for {led_name} at around 1.2mA")
    log_ax.grid(True, which="both", linestyle="--", alpha=0.5)
    log_ax.legend(title="Temperature")
    log_fig.tight_layout()

    if save_path is not None:
        extra_figures = {
            "peak_energy_varshni": energy_fig,
            "integrated_intensity": intensity_fig,
            "arrhenius": arrhenius_fig,
            "fwhm_vs_temperature": fwhm_fig,
            "log_spectra": log_fig,
        }
        for suffix, figure in extra_figures.items():
            output_path = _derived_save_path(save_path, suffix)
            figure.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"Saved {suffix.replace('_', ' ')} plot to {output_path.resolve()}")

    if show:
        plt.show()
    return fig, energy_fig, {
        "temperature_K": temperatures_k,
        "peak_wavelength_nm": peak_wavelengths_nm,
        "peak_energy_eV": peak_energies_ev,
        "integrated_intensity_counts_per_ms_nm": integrated_intensities,
        "fwhm_nm": fwhm_nm,
        "fwhm_uncertainty_nm": fwhm_uncertainties_nm,
        "varshni_parameters": {
            "E0_eV": float(varshni_params[0]),
            "E0_standard_error_eV": varshni_e0_uncertainty,
            "alpha_eV_per_K": float(varshni_params[1]),
            "alpha_fixed": True,
            "beta_K": float(varshni_params[2]),
            "standard_errors": varshni_errors.tolist(),
            "rms_residual_eV": varshni_rms_residual,
            "beta_at_lower_bound": varshni_beta_at_lower_bound,
            "beta_at_upper_bound": varshni_beta_at_upper_bound,
            "fit_temperature_K": varshni_fit_temperature.tolist(),
        },
        "varshni_parameters_free_alpha": {
            "E0_eV": float(varshni_free_params[0]),
            "E0_standard_error_eV": varshni_free_e0_uncertainty,
            "alpha_eV_per_K": float(varshni_free_params[1]),
            "alpha_standard_error_eV_per_K": float(varshni_free_errors[1]),
            "beta_K": float(varshni_free_params[2]),
            "beta_standard_error_K": float(varshni_free_errors[2]),
            "rms_residual_eV": varshni_free_rms_residual,
            "beta_at_bound": varshni_free_beta_at_bound,
            "fit_temperature_K": varshni_fit_temperature.tolist(),
        },
        "quenching_parameters": {
            "I0": float(quench_params[0]),
            "quenching_factor": float(quench_params[1]),
            "activation_energy_eV": float(quench_params[2]),
            "standard_errors": quench_errors.tolist(),
            "residual_standard_deviation": quench_residual_uncertainty,
        },
        "arrhenius_activation_energy_eV": arrhenius_activation_energy_ev,
        "arrhenius_activation_energy_standard_error_eV": (
            arrhenius_activation_energy_uncertainty_ev
        ),
        "arrhenius_uncertainties": {
            "inverse_temperature_K_inv": (
                None
                if arrhenius_x_uncertainty is None
                else arrhenius_x_uncertainty.tolist()
            ),
            "ln_intensity_ratio": arrhenius_y_uncertainty.tolist(),
            "integrated_intensity_residual_std": quench_residual_uncertainty,
            "activation_energy_eV": arrhenius_activation_energy_uncertainty_ev,
        },
        "temperature_uncertainty_K": temperature_uncertainty_k,
        "figures": [
            fig,
            energy_fig,
            intensity_fig,
            arrhenius_fig,
            fwhm_fig,
            log_fig,
        ],
    }


def plot_current_spectral_diagnostics(
    folder: str | os.PathLike[str],
    pattern: str = DEFAULT_PATTERN,
    wl_range: Optional[tuple[float, float]] = (800, 1000),
    led_name: str = "Unknown LED",
    temperature_label: Optional[str] = None,
    show: bool = True,
    save_prefix: Optional[str | os.PathLike[str]] = None,
) -> dict[str, object]:
    """Plot log spectra, peak-energy shift and FWHM over a current sweep."""
    spectra = load_spectra(str(folder), pattern, wl_range)
    if not spectra:
        raise RuntimeError(
            f"No spectrum files matching {pattern!r} were found in {folder}"
        )

    currents = np.asarray([spectrum.current for spectrum in spectra], dtype=float)
    metrics = [
        spectral_metrics(
            spectrum.wavelength, spectrum.counts / spectrum.time_step
        )
        for spectrum in spectra
    ]
    peak_energy = np.asarray([item["peak_energy_eV"] for item in metrics])
    fwhm_nm = np.asarray([item["fwhm_nm"] for item in metrics])
    fwhm_uncertainty_nm = np.asarray(
        [item["fwhm_uncertainty_nm"] for item in metrics]
    )

    suffix = f" at {temperature_label}" if temperature_label else ""
    figures: list[Figure] = []
    log_fig, log_ax = plt.subplots(figsize=(9, 6))
    for spectrum in spectra:
        counts_per_ms = spectrum.counts / spectrum.time_step
        positive = counts_per_ms > 0
        log_ax.plot(
            HC_EV_NM / spectrum.wavelength[positive],
            counts_per_ms[positive],
            label=f"{spectrum.current} mA",
        )
    log_ax.set_yscale("log")
    log_ax.set_xlabel("Photon energy / eV")
    log_ax.set_ylabel("Counts per ms (log scale)")
    log_ax.set_ylim(10)
    log_ax.set_title(f"Log-scale EL spectra for {led_name}{suffix} at 77K")
    log_ax.grid(True, which="both", linestyle="--", alpha=0.5)
    log_ax.legend(title="Current")
    log_fig.tight_layout()
    figures.append(log_fig)

    peak_fig, peak_ax = plt.subplots(figsize=(8, 5))
    peak_ax.plot(currents, peak_energy, "o-")
    peak_ax.set_xlabel("Current / mA")
    peak_ax.set_ylabel("Peak photon energy / eV")
    peak_ax.set_title(f"Peak-energy shift vs current for {led_name}{suffix}")
    peak_ax.grid(True, linestyle="--", alpha=0.5)
    peak_fig.tight_layout()
    figures.append(peak_fig)

    fwhm_fig, fwhm_ax = plt.subplots(figsize=(8, 5))
    fwhm_ax.errorbar(
        currents,
        fwhm_nm,
        yerr=fwhm_uncertainty_nm,
        fmt="o-",
        capsize=3,
        ecolor="black",
        label="Wavelength uncertainty only (1 nm per edge)",
    )
    fwhm_ax.set_xlabel("Current / mA")
    fwhm_ax.set_ylabel("Spectral FWHM / nm")
    fwhm_ax.set_title(f"Spectral width vs current for {led_name}{suffix}")
    fwhm_ax.grid(True, linestyle="--", alpha=0.5)
    fwhm_ax.legend()
    fwhm_fig.tight_layout()
    figures.append(fwhm_fig)

    if save_prefix is not None:
        prefix = Path(save_prefix)
        for name, figure in zip(
            ("log_spectra_by_current", "peak_energy_vs_current", "fwhm_vs_current"),
            figures,
        ):
            output_path = prefix.with_name(f"{prefix.stem}_{name}{prefix.suffix}")
            output_path.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(output_path, dpi=300, bbox_inches="tight")
            print(f"Saved {name.replace('_', ' ')} plot to {output_path.resolve()}")

    if show:
        plt.show()
    return {
        "current_mA": currents.tolist(),
        "peak_energy_eV": peak_energy.tolist(),
        "fwhm_nm": fwhm_nm.tolist(),
        "fwhm_uncertainty_nm": fwhm_uncertainty_nm.tolist(),
        "figures": figures,
    }


if __name__ == "__main__":
    script_folder = Path(__file__).resolve().parent
    run_analysis(
        str(script_folder / "spectra_data"), #todo change
        led_name="Unknown LED",
        wl_range=(800, 1000),
        temperature_label="300K"
    )
    plot_current_spectral_diagnostics(
        script_folder / "lt_data/spectral_data",
        led_name="Unknown LED",
        show=True,
    )
    plot_spectral_vary_t(
        script_folder / "lt_data/spectral_vary_t",
        led_name="Unknown LED",
        wl_range=(800, 1000),
        temperature_uncertainty_k=1.0,
        show=True,
    )