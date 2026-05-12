"""Plot SPP propagation constant for a metal-dielectric interface.

The script uses Au optical constants n' and n'' from Johnson & Christy data.
For a dielectric with epsilon_d = 2 by default:

    beta = k0 * sqrt(epsilon_d * epsilon_m / (epsilon_d + epsilon_m))

where epsilon_m = (n' + i*n'')**2 and k0 = 2*pi/lambda.
"""

from __future__ import annotations

import argparse
import cmath
import importlib.util
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button


PARSER_FILE = Path(__file__).with_name("parse_optical_constants.py")
_parser_spec = importlib.util.spec_from_file_location("parse_optical_constants", PARSER_FILE)
if _parser_spec is None or _parser_spec.loader is None:
    raise ImportError(f"Could not load parser script: {PARSER_FILE}")
_parser_module = importlib.util.module_from_spec(_parser_spec)
_parser_spec.loader.exec_module(_parser_module)

DEFAULT_DATA_FILE = _parser_module.DEFAULT_DATA_FILE
read_optical_constants = _parser_module.read_optical_constants


DEFAULT_DIELECTRIC_EPSILON = 2.0
DEFAULT_OUTPUT_FILE = Path(__file__).with_name("au_spp_propagation_constant.png")
DEFAULT_DISPERSION_OUTPUT_FILE = Path(__file__).with_name("au_spp_frequency_vs_beta.png")
DEFAULT_MARK_WAVELENGTH_UM = 1.55
SPEED_OF_LIGHT_UM_PER_PS = 299.792458


def calculate_spp_propagation_constant(
    wavelengths_um: list[float],
    n_real: list[float],
    n_imag: list[float],
    epsilon_d: float = DEFAULT_DIELECTRIC_EPSILON,
) -> tuple[list[complex], list[complex]]:
    """Calculate SPP effective index and propagation constant beta in 1/um."""
    n_eff_spp: list[complex] = []
    beta_spp: list[complex] = []

    for wavelength_um, n_prime, n_double_prime in zip(wavelengths_um, n_real, n_imag):
        refractive_index_metal = complex(n_prime, n_double_prime)
        epsilon_m = refractive_index_metal**2
        k0 = 2 * math.pi / wavelength_um

        n_eff = cmath.sqrt(epsilon_d * epsilon_m / (epsilon_d + epsilon_m))
        beta = k0 * n_eff

        if beta.imag < 0:
            n_eff = -n_eff
            beta = -beta

        n_eff_spp.append(n_eff)
        beta_spp.append(beta)

    return n_eff_spp, beta_spp


def calculate_dielectric_light_line(
    wavelengths_um: list[float],
    epsilon_d: float = DEFAULT_DIELECTRIC_EPSILON,
) -> tuple[list[float], list[float]]:
    """Calculate dielectric light line beta = k0 * sqrt(epsilon_d) in 1/um."""
    n_d = math.sqrt(epsilon_d)
    beta_light_line = [(2 * math.pi / wavelength_um) * n_d for wavelength_um in wavelengths_um]
    n_eff_light_line = [n_d for _ in wavelengths_um]

    return beta_light_line, n_eff_light_line


def calculate_frequency_thz(wavelengths_um: list[float]) -> list[float]:
    """Calculate ordinary frequency f = c / lambda in THz."""
    return [SPEED_OF_LIGHT_UM_PER_PS / wavelength_um for wavelength_um in wavelengths_um]


def interpolate_at(x_values: list[float], y_values: list[float] | list[complex], x_target: float) -> float | complex:
    """Linearly interpolate a real or complex value at x_target."""
    points = sorted(zip(x_values, y_values), key=lambda point: point[0])

    if x_target < points[0][0] or x_target > points[-1][0]:
        raise ValueError(
            f"Marked wavelength {x_target:g} um is outside the data range "
            f"{points[0][0]:g}...{points[-1][0]:g} um."
        )

    for x_value, y_value in points:
        if abs(x_value - x_target) < 1e-12:
            return y_value

    for (x_left, y_left), (x_right, y_right) in zip(points, points[1:]):
        if x_left <= x_target <= x_right:
            weight = (x_target - x_left) / (x_right - x_left)
            return y_left + (y_right - y_left) * weight

    raise ValueError(f"Could not interpolate value at {x_target:g} um.")


def plot_spp_propagation_constant(
    wavelengths_um: list[float],
    n_eff_spp: list[complex],
    beta_spp: list[complex],
    beta_light_line: list[float],
    n_eff_light_line: list[float],
    epsilon_d: float,
    output_file: Path,
    show_plot: bool,
    save_on_start: bool,
    mark_wavelength_um: float,
) -> None:
    """Plot Re/Im beta and Re/Im n_eff,SPP versus wavelength."""
    beta_real = [beta.real for beta in beta_spp]
    beta_imag = [beta.imag for beta in beta_spp]
    n_eff_real = [n_eff.real for n_eff in n_eff_spp]
    n_eff_imag = [n_eff.imag for n_eff in n_eff_spp]

    fig, ax_beta = plt.subplots(figsize=(9, 5.8), dpi=150)

    ax_beta.plot(wavelengths_um, beta_real, marker="^", linewidth=1.8, markersize=4, label=r"Re($\beta$)")
    ax_beta.plot(wavelengths_um, beta_imag, marker="v", linewidth=1.8, markersize=4, label=r"Im($\beta$)")
    ax_beta.plot(wavelengths_um, beta_light_line, color="black", linestyle=":", linewidth=2.0, label=r"Dielectric light line $k_0 n_d$")
    marked_beta = interpolate_at(wavelengths_um, beta_spp, mark_wavelength_um)
    marked_light_line = interpolate_at(wavelengths_um, beta_light_line, mark_wavelength_um)
    ax_beta.axvline(mark_wavelength_um, color="tab:purple", linestyle="--", linewidth=1.2, alpha=0.75)
    ax_beta.scatter([mark_wavelength_um], [marked_beta.real], color="tab:purple", marker="*", s=150, zorder=5, label=rf"$\lambda = {mark_wavelength_um:g}\,\mu$m")
    ax_beta.scatter([mark_wavelength_um], [marked_light_line], color="black", marker="*", s=110, zorder=5)
    ax_beta.set_title(rf"SPP propagation constant, $\varepsilon_d = {epsilon_d:g}$")
    ax_beta.set_xlabel(r"Wavelength $\lambda$, $\mu$m")
    ax_beta.set_ylabel(r"$\beta$, $\mu$m$^{-1}$")
    ax_beta.grid(True, which="both", alpha=0.3)
    ax_beta.legend(loc="upper left")

    ax_neff = ax_beta.twinx()
    ax_neff.plot(wavelengths_um, n_eff_real, linestyle="--", color="tab:green", alpha=0.75, label=r"Re($n_{eff,SPP}$)")
    ax_neff.plot(wavelengths_um, n_eff_imag, linestyle="--", color="tab:red", alpha=0.75, label=r"Im($n_{eff,SPP}$)")
    ax_neff.plot(wavelengths_um, n_eff_light_line, color="gray", linestyle=":", alpha=0.75, label=r"$n_d = \sqrt{\varepsilon_d}$")
    marked_n_eff = interpolate_at(wavelengths_um, n_eff_spp, mark_wavelength_um)
    ax_neff.scatter([mark_wavelength_um], [marked_n_eff.real], color="tab:green", marker="*", s=110, zorder=5)
    ax_neff.set_ylabel(r"$n_{eff,SPP}$")
    ax_neff.legend(loc="upper right")

    fig.subplots_adjust(bottom=0.18)

    def save_current_figure(_event: object | None = None) -> None:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"Saved plot to: {output_file}")

    save_button_axes = fig.add_axes((0.78, 0.035, 0.18, 0.07))
    save_button = Button(save_button_axes, "Save PNG")
    save_button.on_clicked(save_current_figure)
    setattr(fig, "_save_button", save_button)

    if save_on_start:
        save_current_figure()

    if show_plot:
        plt.show()


def plot_spp_frequency_vs_beta(
    frequencies_thz: list[float],
    beta_spp: list[complex],
    beta_light_line: list[float],
    epsilon_d: float,
    output_file: Path,
    show_plot: bool,
    save_on_start: bool,
    mark_wavelength_um: float,
) -> None:
    """Plot SPP dispersion as ordinary frequency versus propagation constant."""
    spp_points = sorted((beta.real, frequency) for beta, frequency in zip(beta_spp, frequencies_thz))
    light_line_points = sorted(zip(beta_light_line, frequencies_thz))

    beta_spp_real = [point[0] for point in spp_points]
    frequency_spp = [point[1] for point in spp_points]
    beta_light_sorted = [point[0] for point in light_line_points]
    frequency_light_line = [point[1] for point in light_line_points]

    fig, ax = plt.subplots(figsize=(7.2, 5.8), dpi=150)

    ax.plot(beta_spp_real, frequency_spp, marker="^", linewidth=1.8, markersize=4, label=r"SPP: $f(Re(\beta))$")
    ax.plot(beta_light_sorted, frequency_light_line, color="black", linestyle=":", linewidth=2.0, label=r"Dielectric light line")
    marked_frequency = SPEED_OF_LIGHT_UM_PER_PS / mark_wavelength_um
    marked_beta = interpolate_at(
        [SPEED_OF_LIGHT_UM_PER_PS / frequency for frequency in frequencies_thz],
        beta_spp,
        mark_wavelength_um,
    )
    marked_light_line = interpolate_at(
        [SPEED_OF_LIGHT_UM_PER_PS / frequency for frequency in frequencies_thz],
        beta_light_line,
        mark_wavelength_um,
    )
    ax.axhline(marked_frequency, color="tab:purple", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.scatter([marked_beta.real], [marked_frequency], color="tab:purple", marker="*", s=150, zorder=5, label=rf"$\lambda = {mark_wavelength_um:g}\,\mu$m")
    ax.scatter([marked_light_line], [marked_frequency], color="black", marker="*", s=110, zorder=5)
    ax.annotate(
        rf"{mark_wavelength_um:g} $\mu$m\n{marked_frequency:.1f} THz",
        xy=(marked_beta.real, marked_frequency),
        xytext=(8, 8),
        textcoords="offset points",
        fontsize=8,
    )

    ax.set_title(rf"SPP dispersion, $\varepsilon_d = {epsilon_d:g}$")
    ax.set_xlabel(r"Propagation constant Re($\beta$), $\mu$m$^{-1}$")
    ax.set_ylabel(r"Frequency $f$, THz")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")

    fig.subplots_adjust(bottom=0.18)

    def save_current_figure(_event: object | None = None) -> None:
        fig.savefig(output_file, bbox_inches="tight")
        print(f"Saved plot to: {output_file}")

    save_button_axes = fig.add_axes((0.78, 0.035, 0.18, 0.07))
    save_button = Button(save_button_axes, "Save PNG")
    save_button.on_clicked(save_current_figure)
    setattr(fig, "_save_button", save_button)

    if save_on_start:
        save_current_figure()

    if show_plot:
        plt.show()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot SPP propagation constant beta for Au.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="Path to TXT file with 'wl n' and 'wl k' blocks.",
    )
    parser.add_argument(
        "--epsilon-d",
        type=float,
        default=DEFAULT_DIELECTRIC_EPSILON,
        help="Dielectric permittivity near metal. Default: 2.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Path where the PNG plot will be saved.",
    )
    parser.add_argument(
        "--dispersion-output",
        type=Path,
        default=DEFAULT_DISPERSION_OUTPUT_FILE,
        help="Path where the frequency-versus-beta PNG plot will be saved.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the plot without opening an interactive window.",
    )
    parser.add_argument(
        "--save-on-start",
        action="store_true",
        help="Save the plot immediately when the script starts.",
    )
    parser.add_argument(
        "--mark-wavelength-um",
        type=float,
        default=DEFAULT_MARK_WAVELENGTH_UM,
        help="Wavelength marker in micrometers. Default: 1.55 um = 1550 nm.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wavelengths_um, n_real, n_imag = read_optical_constants(args.data)
    n_eff_spp, beta_spp = calculate_spp_propagation_constant(
        wavelengths_um=wavelengths_um,
        n_real=n_real,
        n_imag=n_imag,
        epsilon_d=args.epsilon_d,
    )
    beta_light_line, n_eff_light_line = calculate_dielectric_light_line(
        wavelengths_um=wavelengths_um,
        epsilon_d=args.epsilon_d,
    )
    frequencies_thz = calculate_frequency_thz(wavelengths_um)
    plot_spp_propagation_constant(
        wavelengths_um=wavelengths_um,
        n_eff_spp=n_eff_spp,
        beta_spp=beta_spp,
        beta_light_line=beta_light_line,
        n_eff_light_line=n_eff_light_line,
        epsilon_d=args.epsilon_d,
        output_file=args.output,
        show_plot=False,
        save_on_start=args.save_on_start or args.no_show,
        mark_wavelength_um=args.mark_wavelength_um,
    )
    plot_spp_frequency_vs_beta(
        frequencies_thz=frequencies_thz,
        beta_spp=beta_spp,
        beta_light_line=beta_light_line,
        epsilon_d=args.epsilon_d,
        output_file=args.dispersion_output,
        show_plot=False,
        save_on_start=args.save_on_start or args.no_show,
        mark_wavelength_um=args.mark_wavelength_um,
    )

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
