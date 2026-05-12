"""Plot optical constants of Au from Johnson & Christy tabular data.

The input file is expected to contain two blocks like:

    wl    n
    0.1879 1.28
    ...

    wl    k
    0.1879 1.188
    ...

Here wl is wavelength in micrometers, n is the real part n' of the
complex refractive index, and k is the imaginary part n''.
"""

from __future__ import annotations

import argparse
import importlib.util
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


DEFAULT_OUTPUT_FILE = Path(__file__).with_name("au_johnson_christy_n_npp.png")


def plot_optical_constants(
    wavelengths_um: list[float],
    n_real: list[float],
    n_imag: list[float],
    output_file: Path,
    show_plot: bool,
    save_on_start: bool,
) -> None:
    """Plot n' and n'' versus wavelength."""
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)

    ax.plot(wavelengths_um, n_real, marker="o", linewidth=1.8, markersize=4, label=r"$n'$")
    ax.plot(wavelengths_um, n_imag, marker="s", linewidth=1.8, markersize=4, label=r"$n''$")

    ax.set_title("Optical constants of Au, Johnson & Christy 1972")
    ax.set_xlabel(r"Wavelength $\lambda$, $\mu$m")
    ax.set_ylabel(r"Refractive index components $n'$ and $n''$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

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
    parser = argparse.ArgumentParser(
        description="Plot wavelength dependence of n' and n'' for Au."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="Path to TXT file with 'wl n' and 'wl k' blocks.",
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
    plot_optical_constants(
        wavelengths_um=wavelengths_um,
        n_real=n_real,
        n_imag=n_imag,
        output_file=args.output,
        show_plot=not args.no_show,
        save_on_start=args.save_on_start or args.no_show,
    )


if __name__ == "__main__":
    main()
