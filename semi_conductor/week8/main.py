"""Analysis of LED I/V and light output data.

Reads several repeat runs, averages them (uncertainty = half the range
between runs), fits straight lines to chosen regions and makes these plots:
I vs V, ln(I) vs V (with a Shockley diode fit), the R_s sweep,
ln(I) vs ln(sqrt(L)) and efficiency vs I.

Diode parameters: in the low-current region (first ln(I) vs V fit) R_s is
negligible, so ln(I) = ln(I_0) + V / (n V_T). That fit gives n from the
gradient and I_0 from the intercept. For any trial n, I_0 is then fixed by
that same region (see i0_from_low_current), so the R_s sweep only has n
(or nothing, if n is fixed) left to fit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.constants import e as q, k as k_B
from scipy.optimize import curve_fit

plt.rcParams.update({
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})


@dataclass
class Measurement:
    """Mean and uncertainty at each point, averaged over runs."""
    mean: np.ndarray
    unc: np.ndarray


@dataclass
class LEDData:
    """Averaged voltage (V), current (A) and photodiode output (V)."""
    voltage: Measurement
    current: Measurement
    sensor: Measurement


@dataclass
class FitResult:
    """Straight line fit y = m*x + c. x and y_fit only include the points used."""
    gradient: float
    intercept: float
    gradient_err: float
    intercept_err: float
    x: np.ndarray
    y_fit: np.ndarray

    def label(self, name: str = "Linear fit") -> str:
        return (f"{name} (m={self.gradient:.4f}±{self.gradient_err:.4f}, "
                f"c={self.intercept:.4f})")


@dataclass
class FitRegion:
    """Which points to fit, plus the legend name and line colour."""
    index_slice: slice
    name: str = "Linear fit"
    colour: str = "IR"


@dataclass
class AnalysisConfig:
    """Settings for one analysis run.

    Files are read as file_prefix0, file_prefix1, ... up to n_runs.
    light_start is the first point used for the light plots (to skip the
    noisy low current points). light_fit_start is the first point of the
    ln(I) vs ln(sqrt(L)) fit, counted in the full data set.
    light_fit_end is the first point excluded from that fit; None uses the
    final data point. A negative value excludes that many points from the end.
    The first entry of ln_iv_fits is the low-current region used to get
    n and I_0 (R_s assumed negligible there).
    """
    file_prefix: str = "i_v_data_"
    n_runs: int = 4
    led_name: str = "Unknown LED at 77K"
    temperature_k: float = 77.0
    separator: str = "\t"
    voltage_col: str = "Diode Voltage"
    current_col: str = "Diode Current"
    sensor_col: str = "Sensor Output (V)"
    iv_fit: FitRegion = field(
        default_factory=lambda: FitRegion(slice(-4, None), "Linear fit", "red"))
    ln_iv_fits: Sequence[FitRegion] = field(default_factory=lambda: [
        FitRegion(slice(1, 10), "Linear fit 1", "red"),
        FitRegion(slice(11, 20), "Linear fit 2", "orange"),
    ])
    light_start: int = 33
    light_fit_start: int = 42
    light_fit_end: int | None = None
    light_fit_2_start: int = 2
    light_fit_2_end: int = 7


# Loading
def load_run(filename: str, config: AnalysisConfig):
    """Read one file and return (voltage, current, sensor) arrays."""
    df = pd.read_csv(filename, sep=config.separator)
    df.columns = df.columns.str.strip()
    return tuple(
        df[col].to_numpy(dtype=float)
        for col in (config.voltage_col, config.current_col, config.sensor_col)
    )


def average_runs(runs: Sequence[np.ndarray]) -> Measurement:
    """Mean over runs, with half the max-min range as the uncertainty."""
    stacked = np.vstack(runs)
    return Measurement(np.mean(stacked, axis=0), np.ptp(stacked, axis=0) / 2)


def load_led_data(config: AnalysisConfig) -> LEDData:
    """Load every run and average them."""
    volts, currents, sensors = [], [], []
    for n in range(config.n_runs):
        v, i, s = load_run(f"{config.file_prefix}{n}", config)
        volts.append(v)
        currents.append(i)
        sensors.append(s) 
    return LEDData(average_runs(volts), average_runs(currents), average_runs(sensors))


# Fitting

def linear_model(x, m, c):
    return m * x + c


def ln_with_uncertainty(values, unc, power=1.0):
    """Return power*ln(values) and its uncertainty, power*unc/values.

    Non-positive values return np.nan for both value and uncertainty.
    """
    values = np.asarray(values, dtype=float)
    unc = np.asarray(unc, dtype=float)

    out_val = np.full_like(values, np.nan)
    out_unc = np.full_like(values, np.nan)

    valid = values > 0
    out_val[valid] = power * np.log(values[valid])
    out_unc[valid] = abs(power) * unc[valid] / values[valid]

    return out_val, out_unc


def fit_line(x, y, sigma=None, weighted_params=False) -> Optional[FitResult]:
    """Fit a straight line, ignoring nan/inf points.

    If sigma is given, points with sigma <= 0 are dropped too and the errors
    on m and c come from a weighted curve_fit. m and c themselves come from
    an unweighted polyfit unless weighted_params is True. Returns None if
    fewer than 2 points are left.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    if sigma is not None:
        valid &= np.isfinite(sigma) & (sigma > 0)
    if valid.sum() < 2:
        return None

    x, y = x[valid], y[valid]
    s = sigma[valid] if sigma is not None else None

    m, c = np.polyfit(x, y, deg=1)
    m_err = c_err = np.nan
    try:
        popt, pcov = curve_fit(linear_model, x, y, sigma=s,
                               absolute_sigma=s is not None)
        m_err, c_err = np.sqrt(np.diag(pcov))
        if weighted_params and s is not None:
            m, c = popt
    except (RuntimeError, ValueError):
        pass  # errors stay as nan

    return FitResult(m, c, m_err, c_err, x, linear_model(x, m, c))


def fit_region(x, y, sigma, region: FitRegion, **kwargs) -> Optional[FitResult]:
    """Run fit_line on the points picked out by a FitRegion."""
    sl = region.index_slice
    return fit_line(x[sl], y[sl], None if sigma is None else sigma[sl], **kwargs)


# Plots

def plot_iv(data: LEDData, config: AnalysisConfig) -> tuple[Figure, Optional[FitResult]]:
    """I vs V with a linear fit over config.iv_fit."""
    fig, ax = plt.subplots()
    ax.errorbar(data.voltage.mean, data.current.mean,
                yerr=data.current.unc, xerr=data.voltage.unc, fmt="o",
                ecolor="black", capsize=3)

    fit = fit_region(data.voltage.mean, data.current.mean, data.current.unc,
                     config.iv_fit)
    if fit is not None:
        ax.plot(fit.x, fit.y_fit, color=config.iv_fit.colour, linewidth=2,
                alpha=0.7, label=fit.label(config.iv_fit.name))
        ax.legend()

    ax.set_xlabel("Voltage / V")
    ax.set_ylabel("Current / A")
    ax.set_title(f"I/V characteristics for a {config.led_name}")
    return fig, fit


def plot_iv_comparison(
    low_temperature_data: LEDData,
    room_temperature_data: LEDData,
) -> Figure:
    """Compare low-temperature and room-temperature I/V measurements."""
    fig, ax = plt.subplots()
    ax.errorbar(
        low_temperature_data.voltage.mean,
        low_temperature_data.current.mean,
        yerr=low_temperature_data.current.unc,
        xerr=low_temperature_data.voltage.unc,
        fmt="o",
        markersize=5,
        capsize=3,
        label="Low temperature (77 K)",
    )
    ax.errorbar(
        room_temperature_data.voltage.mean,
        room_temperature_data.current.mean,
        yerr=room_temperature_data.current.unc,
        xerr=room_temperature_data.voltage.unc,
        fmt="s",
        markersize=5,
        capsize=3,
        label="Room temperature",
    )
    ax.set_xlabel("Voltage / V")
    ax.set_ylabel("Current / A")
    ax.set_title("I/V characteristics at low and room temperatures")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_ln_iv(data: LEDData, config: AnalysisConfig) -> tuple[Figure, list]:
    """ln(I) vs V with one linear fit per region in config.ln_iv_fits."""
    ln_i, ln_i_unc = ln_with_uncertainty(data.current.mean, data.current.unc)

    fig, ax = plt.subplots()
    ax.errorbar(data.voltage.mean, ln_i, yerr=ln_i_unc, xerr=data.voltage.unc,
                fmt="o", label="Data", markersize=5, capsize=3, ecolor="black")

    fits = []
    for region in config.ln_iv_fits:
        fit = fit_region(data.voltage.mean, ln_i, ln_i_unc, region)
        fits.append(fit)
        if fit is not None:
            ax.plot(fit.x, fit.y_fit, color=region.colour, linewidth=2,
                    alpha=0.7, label=fit.label(region.name))

    ax.set_xlabel("Voltage / V")
    ax.set_ylabel("ln(Current / A)")
    ax.set_title(f"ln(I) vs V characteristics for a {config.led_name}")
    ax.legend()
    return fig, fits


# Shockley diode fit and series resistance sweep

def diode_ln_i(v_eff, ln_i0, n, temp_k):
    """Exact ln(I) from the Shockley diode equation for V_eff = V - I*R_s."""
    vt = n * k_B * temp_k / q
    x = v_eff / vt
    # Avoid overflow in expm1 for large x where exp(x) - 1 == exp(x)
    return ln_i0 + np.where(x > 50, x, np.log(np.expm1(np.minimum(x, 50))))


def diode_params_from_fit(fit: FitResult, temp_k: float = 295.0) -> dict:
    """n and I_0 straight from a ln(I) vs V line (low-current region).

    ln(I) = ln(I_0) + V/(n V_T), so n = q / (m k T) and I_0 = exp(c).
    """
    n = q / (fit.gradient * k_B * temp_k)
    n_err = abs(n * fit.gradient_err / fit.gradient)
    i0 = float(np.exp(fit.intercept))
    i0_err = i0 * fit.intercept_err
    return {"n": n, "n_err": n_err, "i0": i0, "i0_err": i0_err}


def i0_from_low_current(data: LEDData, region_slice: slice, n: float,
                        temp_k: float = 295.0) -> float:
    """I_0 for a given n, from the low-current region (first ln(I) vs V fit).

    R_s is taken as negligible there, so V_eff = V. With n fixed the gradient
    is fixed too, and the least squares intercept is the mean over the
    region of ln(I) - [Shockley ln(I) with I_0 = 1]. Every point counts
    equally.
    """
    v = data.voltage.mean[region_slice]
    ln_i, _ = ln_with_uncertainty(data.current.mean[region_slice],
                                  data.current.unc[region_slice])
    valid = np.isfinite(v) & np.isfinite(ln_i) & (v > 0)
    if valid.sum() < 1:
        raise ValueError("No valid points in the low-current region.")
    ln_i0 = np.mean(ln_i[valid] - diode_ln_i(v[valid], 0.0, n, temp_k))
    return float(np.exp(ln_i0))


def sweep_rs_full_diode(
    data: LEDData,
    low_current_slice: slice,
    temp_k: float = 295.0,
    fixed_n: Optional[float] = None,
    fit_slice: slice = slice(1, None),
    rs_min: float = 0.0,
    rs_max: float = 50.0,
    n_steps: int = 1000,
):
    """Sweep R_s, fitting the full Shockley equation to ln(I) at each value.

    For every n tried, I_0 comes from the low-current fit region
    (i0_from_low_current), so I_0 is not a free parameter. If fixed_n is
    given there is nothing left to fit at each R_s; otherwise only n is
    fitted. The fit is unweighted (every point counts equally in ln(I)),
    the score is the RMS residual and the best R_s minimises it.
    """
    v = data.voltage.mean[fit_slice]
    i = data.current.mean[fit_slice]
    ln_i, _ = ln_with_uncertainty(i, data.current.unc[fit_slice])

    valid = np.isfinite(v) & np.isfinite(ln_i)
    v, i, ln_i = v[valid], i[valid], ln_i[valid]

    def ln_i0_of_n(n):
        return np.log(i0_from_low_current(data, low_current_slice, n, temp_k))

    rs_values = np.linspace(rs_min, rs_max, n_steps)
    scores = np.full_like(rs_values, np.nan)
    fitted = {}

    for idx, rs in enumerate(rs_values):
        v_eff = v - i * rs
        if np.any(v_eff <= 0):
            continue
        try:
            if fixed_n is not None:
                n_val = float(fixed_n)
            else:
                popt, _ = curve_fit(
                    lambda ve, n: diode_ln_i(ve, ln_i0_of_n(n), n, temp_k),
                    v_eff, ln_i, p0=[2.0], bounds=([0.5], [20.0]))
                n_val = float(popt[0])

            ln_i0_val = ln_i0_of_n(n_val)
            resid = ln_i - diode_ln_i(v_eff, ln_i0_val, n_val, temp_k)
            scores[idx] = np.sqrt(np.mean(resid ** 2))
            fitted[idx] = (float(np.exp(ln_i0_val)), n_val)
        except (RuntimeError, ValueError):
            continue

    if np.all(np.isnan(scores)):
        raise RuntimeError("No valid R_s values found; check fit_slice and rs_max.")

    best_idx = int(np.nanargmin(scores))
    best_i0, best_n = fitted[best_idx]
    return float(rs_values[best_idx]), best_i0, best_n, rs_values, scores


def overlay_diode_fit(
    fig: Figure,
    data: LEDData,
    best_rs: float,
    best_i0: float,
    best_n: float,
    temp_k: float = 295.0,
    fit_slice: slice = slice(1, None),
) -> None:
    """Plot the fitted Shockley diode equation onto an existing ln(I) vs V figure."""
    ax = fig.axes[0]

    v = data.voltage.mean[fit_slice]
    i = data.current.mean[fit_slice]
    v_eff = v - i * best_rs

    valid = v_eff > 0
    v_plot = v[valid]
    ln_i_model = diode_ln_i(v_eff[valid], np.log(best_i0), best_n, temp_k)

    ax.plot(
        v_plot,
        ln_i_model,
        color="green",
        linestyle="--",
        linewidth=2,
        label=f"Diode fit ($R_s$={best_rs:.2f} Ω, n={best_n:.2f})",
    )
    ax.legend()


def plot_rs_sweep(rs_values, scores, best_rs) -> Figure:
    """RMS residual in ln(I) against trial R_s."""
    fig, ax = plt.subplots()
    ax.plot(rs_values, scores, color="blue")
    ax.axvline(best_rs, color="green", linestyle="--",
               label=f"Best $R_s$ = {best_rs:.2f} Ω")
    ax.set_xlabel("Trial $R_s$ / Ω")
    ax.set_ylabel("RMS residual in ln(I)")
    ax.set_title("Series resistance sweep (unweighted Shockley fit)")
    ax.legend()
    return fig


def background_corrected_sensor(data: LEDData, config: AnalysisConfig) -> Measurement:
    """Use the low-current sensor level as a relative dark-signal reference."""
    baseline_end = min(max(config.light_fit_start, 1), len(data.sensor.mean))
    baseline = float(np.median(data.sensor.mean[:baseline_end]))
    baseline_unc = float(np.median(data.sensor.unc[:baseline_end]))
    high_current = data.sensor.mean[baseline_end:]
    direction = 1.0
    if high_current.size and np.median(high_current) < baseline:
        direction = -1.0

    return Measurement(
        direction * (data.sensor.mean - baseline),
        np.hypot(data.sensor.unc, baseline_unc),
    )


def plot_light_vs_current(
    data: LEDData,
    config: AnalysisConfig,
) -> tuple[Figure, Optional[FitResult], Optional[FitResult]]:
    """ln(I) vs ln(sqrt(L)), taking L as the photodiode output."""
    start = config.light_start
    sensor_signal = background_corrected_sensor(data, config)
    ln_sqrt_l, ln_sqrt_l_unc = ln_with_uncertainty(
        sensor_signal.mean[start:], sensor_signal.unc[start:], power=0.5)
    ln_i, ln_i_unc = ln_with_uncertainty(
        data.current.mean[start:], data.current.unc[start:])

    fit_from = config.light_fit_start - start
    fit_to = (
        None
        if config.light_fit_end is None
        else (
            config.light_fit_end
            if config.light_fit_end < 0
            else config.light_fit_end - start
        )
    )
    fit_slice = slice(fit_from, fit_to)
    fit = fit_line(
        ln_sqrt_l[fit_slice],
        ln_i[fit_slice],
        ln_i_unc[fit_slice],
    )
    fit_2_slice = slice(config.light_fit_2_start, config.light_fit_2_end)
    fit_2 = fit_line(
        ln_sqrt_l[fit_2_slice],
        ln_i[fit_2_slice],
        ln_i_unc[fit_2_slice],
    )

    fig, ax = plt.subplots()
    ax.errorbar(ln_sqrt_l, ln_i, yerr=ln_i_unc, xerr=ln_sqrt_l_unc, fmt="o",
                label="Sensor data", markersize=5, capsize=3, ecolor="black")
    if fit is not None:
        ax.plot(fit.x, fit.y_fit, color="orange", linewidth=2, alpha=0.7,
                label=fit.label())
    if fit_2 is not None:
        ax.plot(fit_2.x, fit_2.y_fit, color="green", linewidth=2, alpha=0.7,
                label=fit_2.label("Linear fit 2"))
    ax.set_xlabel(r"ln(relative sensor signal$^{1/2}$)")
    ax.set_ylabel("ln(Current / A)")
    ax.set_title("ln(I) vs ln(L$^{1/2}$)")
    ax.legend()
    return fig, fit, fit_2


def plot_efficiency(data: LEDData, config: AnalysisConfig) -> Figure:
    """Photodiode output / current against current (uncertainties added in quadrature)."""
    s = slice(config.light_start, None)
    sensor_signal = background_corrected_sensor(data, config)
    sensor, sensor_unc = sensor_signal.mean[s], sensor_signal.unc[s]
    current, current_unc = data.current.mean[s], data.current.unc[s]

    with np.errstate(divide="ignore", invalid="ignore"):
        efficiency = sensor / current
        efficiency_unc = np.abs(efficiency) * np.sqrt(
            (sensor_unc / sensor) ** 2 + (current_unc / current) ** 2
        )

    fig, ax = plt.subplots()
    ax.errorbar(current, efficiency, xerr=current_unc, yerr=efficiency_unc,
                fmt="o", markersize=5, capsize=3, ecolor="black")
    ax.set_xlabel("Current / A")
    ax.set_ylabel("Efficiency (Sensor Output / Current) / V A$^{-1}$")
    ax.set_title(f"Relative efficiency vs current for a {config.led_name}")
    return fig


def run_analysis(config: AnalysisConfig, show: bool = True) -> dict:
    """Load data, make all the plots, return the fits and figures in a dict."""
    data = load_led_data(config)
    temp_k = config.temperature_k
    low_current_slice = config.ln_iv_fits[0].index_slice

    fig1, iv_fit = plot_iv(data, config)
    fig2, ln_iv_fits = plot_ln_iv(data, config)

    low_current_fit = ln_iv_fits[0]
    if low_current_fit is None:
        raise RuntimeError("The configured low-current ln(I)-V fit has too few valid points.")
    low_current_params = diode_params_from_fit(low_current_fit, temp_k)
    print(
        f"Low-current ideality estimate at {temp_k:g} K: "
        f"n = {low_current_params['n']:.3f} ± "
        f"{low_current_params['n_err']:.3f}"
    )

    best_rs, best_i0, best_n, rs_values, scores = sweep_rs_full_diode(
        data, low_current_slice, temp_k=temp_k,
        fixed_n=None,
        rs_min=0, rs_max=50, fit_slice=slice(1, None))
    overlay_diode_fit(fig2, data, best_rs, best_i0, best_n, temp_k=temp_k)
    fig_rs = plot_rs_sweep(rs_values, scores, best_rs)
    print(
        f"Full Shockley fit at {temp_k:g} K: R_s = {best_rs:.3f} ohm, "
        f"I_0 = {best_i0:.3e} A, n = {best_n:.3f}"
    )

    fig3, light_fit, light_fit_2 = plot_light_vs_current(data, config)
    fig4 = plot_efficiency(data, config)
    z_parameter = (
        2 / light_fit.gradient
        if light_fit is not None and light_fit.gradient > 0
        else None
    )
    if z_parameter is not None:
        print(f"Recombination exponent estimate from the primary light fit: z = {z_parameter:.3f}")

    if show:
        plt.show()

    return {"iv": iv_fit, "ln_iv": ln_iv_fits, "light": light_fit,
            "light_fit_2": light_fit_2,
            "rs": best_rs, "i0": best_i0, "n": best_n,
            "low_current_ideality": low_current_params,
            "z_parameter": z_parameter,
            "figures": [fig1, fig2, fig_rs, fig3, fig4]}


if __name__ == "__main__":
    low_temperature_config = AnalysisConfig(
        file_prefix="lt_data/i_v_data_",
        n_runs=4,
        led_name="LED at 77 K",
        temperature_k=77.0,
    )
    room_temperature_config = AnalysisConfig(
        file_prefix="i_v_data_",
        n_runs=4,
        led_name="LED at room temperature",
    )
    plot_iv_comparison(
        load_led_data(low_temperature_config),
        load_led_data(room_temperature_config),
    )
    run_analysis(low_temperature_config, show=False)
    plt.show()