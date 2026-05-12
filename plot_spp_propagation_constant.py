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
    ax_beta.set_title(rf"SPP propagation constant, $\varepsilon_d = {epsilon_d:g}$")
    ax_beta.set_xlabel(r"Wavelength $\lambda$, $\mu$m")
    ax_beta.set_ylabel(r"$\beta$, $\mu$m$^{-1}$")
    ax_beta.grid(True, which="both", alpha=0.3)
    ax_beta.legend(loc="upper left")

    ax_neff = ax_beta.twinx()
    ax_neff.plot(wavelengths_um, n_eff_real, linestyle="--", color="tab:green", alpha=0.75, label=r"Re($n_{eff,SPP}$)")
    ax_neff.plot(wavelengths_um, n_eff_imag, linestyle="--", color="tab:red", alpha=0.75, label=r"Im($n_{eff,SPP}$)")
    ax_neff.plot(wavelengths_um, n_eff_light_line, color="gray", linestyle=":", alpha=0.75, label=r"$n_d = \sqrt{\varepsilon_d}$")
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
        "--no-show",
        action="store_true",
        help="Save the plot without opening an interactive window.",
    )
    parser.add_argument(
        "--save-on-start",
        action="store_true",
        help="Save the plot immediately when the script starts.",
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
    plot_spp_propagation_constant(
        wavelengths_um=wavelengths_um,
        n_eff_spp=n_eff_spp,
        beta_spp=beta_spp,
        beta_light_line=beta_light_line,
        n_eff_light_line=n_eff_light_line,
        epsilon_d=args.epsilon_d,
        output_file=args.output,
        show_plot=not args.no_show,
        save_on_start=args.save_on_start or args.no_show,
    )


if __name__ == "__main__":
    main()
