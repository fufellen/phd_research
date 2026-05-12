"""Read optical constants from a refractiveindex.info TXT file.

The expected input format contains two blocks:

    wl    n
    0.1879 1.28
    ...

    wl    k
    0.1879 1.188
    ...

Here wl is wavelength in micrometers, n is n' and k is n''.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DEFAULT_DATA_FILE = Path(
    r"C:\Users\mrfuf\Мой диск (mr.fufelen@gmail.com)\Obsidian\PhD\Optical constants of Au (Gold)\Johnson and Christy 1972_ n,k 0.188_1.937µm.txt"
)
DEFAULT_CSV_FILE = Path(__file__).with_name("au_johnson_christy_n_npp.csv")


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


def write_optical_constants_csv(
    output_file: Path,
    wavelengths_um: list[float],
    n_real: list[float],
    n_imag: list[float],
) -> None:
    """Save parsed optical constants to CSV."""
    with output_file.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["wavelength_um", "n_real", "n_imag"])
        writer.writerows(zip(wavelengths_um, n_real, n_imag))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse Au optical constants TXT file.")
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_FILE,
        help="Path to TXT file with 'wl n' and 'wl k' blocks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CSV_FILE,
        help="Path where parsed CSV will be saved.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    wavelengths_um, n_real, n_imag = read_optical_constants(args.data)
    write_optical_constants_csv(args.output, wavelengths_um, n_real, n_imag)
    print(f"Parsed {len(wavelengths_um)} rows.")
    print(f"Saved CSV to: {args.output}")


if __name__ == "__main__":
    main()
