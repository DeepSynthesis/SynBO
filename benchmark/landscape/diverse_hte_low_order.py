"""Exact interaction-order analysis across five non-Pd HTE datasets."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import re
from subprocess import check_output
import xml.etree.ElementTree as ET

from bartosz_low_order import exact
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results/diverse_hte_low_order.csv"


def deoxyfluorination(data):
    frame = pd.read_csv(data / "bandit/datasets/deoxyf.csv")
    frame["capped yield"] = frame["yield"].clip(upper=100)
    name = "Alcohol deoxyfluorination"
    factors = ("substrate_name", "fluoride_name", "base_name")
    targets = [(name, "yield", "yield"), (name, "capped yield", "yield capped at 100%")]
    yield from exact(frame, factors, targets, scope="complete design")


def nickel_borylation(data):
    directory = data / "bandit/datasets"
    frame = pd.concat([
        pd.read_csv(directory / f"nib-{solvent}.csv").assign(solvent=solvent)
        for solvent in ("etoh", "meoh")
    ], ignore_index=True)
    factors = ("electrophile_id", "ligand_name", "solvent")
    yield from exact(frame, factors, [("Ni borylation", "yield", "yield")], scope="matched alcohol solvent panels")


def rhodium_hydrogenation(data):
    frame = pd.read_excel(data / "rhodium.xlsx", sheet_name="All data")
    name = "Rh asymmetric olefin hydrogenation"
    targets = [
        (name, "Conversion [-]", "conversion"),
        (name, "Enantiomeric excess [-]", "signed ee"),
        (name, "|ee| [-]", "absolute ee"),
    ]
    main = frame.loc[frame["Data group"].eq("Main data set")]
    if main[["Temperature [°C]", "Hydrogen [bar]"]].nunique().max() != 1:
        raise ValueError("Main Rh grid must have constant temperature and pressure")
    yield from exact(
        main, ("Starting material", "Ligand#", "Solvent", "Time [h]"), targets, scope="main grid"
    )
    pressure = pd.concat([
        main.loc[main["Starting material"].eq("SM1") & main["Time [h]"].eq(16)],
        frame.loc[frame["Data group"].eq("Pressure effect")],
    ])
    yield from exact(
        pressure, ("Ligand#", "Solvent", "Hydrogen [bar]"), targets, scope="SM1 pressure grid"
    )


def chan_lam(data):
    path = data / "chanlam/Modeling/Data/ChanLam_full_dataset.csv"
    name = "Cu Chan–Lam sulfonamide coupling"
    targets = [
        (name, "MonoYield (%)", "monoarylation yield"),
        (name, "BisYield (%)", "bisarylation yield"),
        (name, "TotalYield (%)", "reported total yield"),
        (name, "RAW-MonoYield (%)", "raw monoarylation yield"),
        (name, "RAW-BisYield (%)", "raw bisarylation yield"),
    ]
    factors = ("sulfonamide", "catalyst_name", "solvent", "base")
    frame = pd.read_csv(path, usecols=["Set", "boronic_acid", *factors, *(c for _, c, _ in targets)])
    frame = frame.loc[frame.Set.eq("Train")].assign(base=lambda d: d.base.fillna("No base"))
    acids = {
        "COc1ccc(B(O)O)cc1": "4-methoxyphenylboronic acid",
        "OB(O)c1ccc(C(F)(F)F)cc1": "4-(trifluoromethyl)phenylboronic acid",
    }
    cores = []
    for acid, panel in frame.groupby("boronic_acid"):
        base_sets = panel.groupby(["catalyst_name", "solvent"]).base.agg(set)
        shared_bases = set.intersection(*base_sets)
        core = panel.loc[panel.base.isin(shared_bases)]
        cores.append(core)
        yield from exact(core, factors, targets, scope=acids[acid])

    common_substrates = set.intersection(*(set(core.sulfonamide) for core in cores))
    shared_panel = pd.concat([core.loc[core.sulfonamide.isin(common_substrates)] for core in cores])
    yield from exact(shared_panel, ("boronic_acid", *factors), targets, scope="both acids, shared sulfonamides")


def read_snar_heatmaps(pdf):
    """Read the printed DESI-MS numbers from the four pages of Figs. S3 and S4."""
    xml = check_output(["pdftotext", "-f", "5", "-l", "8", "-bbox", str(pdf), "-"])
    pages = ET.fromstring(xml).findall(".//{*}page")
    page_panels = product((150, 200), (("DIPEA", "NaOtBu"), ("TEA", "no base")))
    amines = tuple(f"R2-A{i}" for i in range(1, 9))
    aryls = tuple(f"R{2 if i == 9 else 1}-B{i}" for i in range(1, 13))
    for page, (temperature, bases) in zip(pages, page_panels, strict=True):
        numbers = defaultdict(list)
        labels = []
        for word in page.findall("{*}word"):
            value = word.text or ""
            y = float(word.attrib["yMin"])
            if re.fullmatch(r"\d+\.\d", value):
                numbers[round(y, 1)].append((float(word.attrib["xMin"]), float(value)))
            if value in amines:
                labels.append((y, value))

        design = product(bases, (0, 1, 4, 15), amines)
        for (base, time, amine), (y, cells), (label_y, label) in zip(
            design, sorted(numbers.items()), sorted(labels), strict=True,
        ):
            if label != amine or abs(label_y - y) > 3 or len(cells) != 13:
                raise ValueError(f"Unexpected heatmap row for {temperature} °C, {base}, {time} h, {amine}")
            # Each row ends with the B12 mono-adduct and then the B12 double-adduct signal.
            for aryl, (_, signal) in zip(aryls, sorted(cells)[:12], strict=True):
                yield base, time, amine, temperature, aryl, signal


def snar(data):
    factors = ("base", "heating_hours", "amine", "temperature", "aryl_halide")
    frame = pd.DataFrame(read_snar_heatmaps(data / "snar.pdf"), columns=[*factors, "ion counts"])
    frame["log1p ion counts"] = np.log1p(frame["ion counts"])
    frame["detected"] = frame["ion counts"].gt(150).astype(float)
    targets = [
        ("SNAr", "ion counts", "DESI-MS signal"),
        ("SNAr", "log1p ion counts", "log DESI-MS signal"),
        ("SNAr", "detected", "signal >150 counts"),
    ]
    heated = frame.loc[frame.heating_hours.gt(0)]
    yield from exact(heated, factors, targets, scope="round 2 heated microtiter plates")
    yield from exact(
        heated.loc[heated.heating_hours.eq(15)],
        tuple(c for c in factors if c != "heating_hours"), targets, scope="round 2 at 15 h",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory containing the five public inputs")
    args = parser.parse_args()
    studies = (deoxyfluorination, nickel_borylation, rhodium_hydrogenation, chan_lam, snar)
    frame = pd.DataFrame(row for run in studies for row in run(args.data))
    frame.to_csv(OUT, index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
