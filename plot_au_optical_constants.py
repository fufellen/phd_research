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
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button


DEFAULT_DATA_FILE = Path(
    r"C:\Users\mrfuf\Мой диск (mr.fufelen@gmail.com)\Obsidian\PhD\Optical constants of Au (Gold)\Johnson and Christy 1972_ n,k 0.188_1.937µm.txt"
)
DEFAULT_OUTPUT_FILE = Path(__file__).with_name("au_johnson_christy_n_npp.png")


def read_optical_constants(path: Path) -> tuple[list[float], list[float], list[float]]:
    """Read wavelength, n' and n'' from a two-block refractiveindex.info TXT file."""
    current_column: str | None = None
    wavelengths_by_column: dict[str, list[float]] = {"n": [], "k": []}
    values_by_column: dict[str, list[float]] = {"n": [], "k": []}

    with path.open("r", encoding="utf-8-sig") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) == 2 and parts[0].lower() == "wl" and parts[1].lower() in {"n", "k"}:
                current_column = parts[1].lower()
                continue

            if current_column is None or len(parts) < 2:
                continue

            wavelength = float(parts[0])
            value = float(parts[1])
            wavelengths_by_column[current_column].append(wavelength)
            values_by_column[current_column].append(value)

    wavelengths_n = wavelengths_by_column["n"]
    wavelengths_k = wavelengths_by_column["k"]
    n_real = values_by_column["n"]
    n_imag = values_by_column["k"]

    if not wavelengths_n or not wavelengths_k:
        raise ValueError("Could not find both 'wl n' and 'wl k' data blocks in the file.")

    if len(wavelengths_n) != len(wavelengths_k):
        raise ValueError("The 'n' and 'k' blocks contain different numbers of rows.")

    if any(abs(wl_n - wl_k) > 1e-12 for wl_n, wl_k in zip(wavelengths_n, wavelengths_k)):
        raise ValueError("Wavelength grids in the 'n' and 'k' blocks do not match.")

    return wavelengths_n, n_real, n_imag


def plot_optical_constants(
    wavelengths_um: list[float],
    n_real: list[float],
    n_imag: list[float],
    output_file: Path,
    show_plot: bool,
    save_on_start: bool,
) -> None:
    """Plot n' and n'' versus wavelength and optionally save the figure."""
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
