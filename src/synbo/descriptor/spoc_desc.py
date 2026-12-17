from pathlib import Path
import numpy as np
from typing import Any
from collections.abc import Sequence
import pandas as pd
from rich.console import Console
from rdkit import Chem
from rdkit.Chem import MACCSkeys, AllChem
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem.EState import Fingerprinter
from rdkit.ML.Descriptors import MoleculeDescriptors


class SPOCDescriptor:
    def __init__(
        self,
        smiles_list: Sequence[str],
        name_list: Sequence[str] | None = None,
        desc_type: str = "OneHot",
        desc_type_to_filename: bool = False,
        rtype: str | None = None,
    ) -> None:
        self.smiles_list = list(smiles_list)
        self.name_list = list(smiles_list) if name_list is None else list(name_list)
        if isinstance(self.smiles_list, pd.Series):
            self.smiles_list = self.smiles_list.tolist()
        if len(self.smiles_list) != len(self.name_list):
            raise ValueError("smiles_list and name_list must have the same length")
        self.desc_type = desc_type
        self.desc_type_to_filename = desc_type_to_filename
        self.desc_names = None
        self.rtype = rtype
        self.console = Console()

    def _smiles_to_mol(self) -> list[Any]:
        """Parse every molecule before calculating descriptors to fail with context."""
        mol_list: list[Any] = []
        for smiles in self.smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Cannot convert SMILES: {smiles}")
            mol_list.append(mol)
        return mol_list

    def one_hot_descriptor(self) -> None:
        """Generate one-hot descriptors for categorical variables."""
        self.desc_array = np.eye(len(self.smiles_list), dtype=int)

    def rdkit_descriptor(self) -> None:
        mol_list = self._smiles_to_mol()

        self.desc_names = [desc_name for desc_name, _ in Chem.Descriptors._descList]
        calc = MoleculeDescriptors.MolecularDescriptorCalculator(self.desc_names)
        self.desc_array = np.array([calc.CalcDescriptors(mol) for mol in mol_list])
        self.desc_array = self.desc_array.round(5)

    def rdkit_fp_descriptor(self, radius: int = 2, fp_length: int = 1024) -> None:
        mol_list = self._smiles_to_mol()
        match self.desc_type:
            case "RDKitFP":
                self.desc_array = np.array([list(Chem.RDKFingerprint(mol=mol, maxPath=radius, fpSize=fp_length)) for mol in mol_list])

            case "RDKitLinear":
                self.desc_array = np.array(
                    [list(Chem.RDKFingerprint(mol=mol, maxPath=radius, branchedPaths=False, fpSize=fp_length)) for mol in mol_list]
                )

            case "AtomPaires" | "AtomPairs":
                generator = Chem.rdFingerprintGenerator.GetAtomPairGenerator(fpSize=fp_length)
                self.desc_array = generator.GetFingerprints(mol_list)
                self.desc_array = np.array([[x for x in fp] for fp in self.desc_array])

            case "TopologicalTorsions":
                tt_generator = Chem.rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=fp_length)
                self.desc_array = tt_generator.GetFingerprints(mol_list)
                self.desc_array = np.array([[x for x in fp] for fp in self.desc_array])

            case "MACCSKeys":
                self.desc_array = np.array([list(MACCSkeys.GenMACCSKeys(mol)) for mol in mol_list])

            case "Morgan":
                mg_generator = AllChem.GetMorganGenerator(radius=radius, fpSize=fp_length)
                self.desc_array = mg_generator.GetFingerprints(mol_list)
                self.desc_array = np.array([[x for x in fp] for fp in self.desc_array])

            case "FeaturedMorgan":
                inv_gen = Chem.rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
                mg_generator = AllChem.GetMorganGenerator(radius=radius, fpSize=fp_length, atomInvariantsGenerator=inv_gen)
                self.desc_array = mg_generator.GetFingerprints(mol_list)
                self.desc_array = np.array([[x for x in fp] for fp in self.desc_array])

            case "Avalon":
                self.desc_array = np.array([list(pyAvalonTools.GetAvalonFP(mol, nBits=fp_length)) for mol in mol_list])

            case "LayeredFingerprint":
                self.desc_array = np.array([list(Chem.LayeredFingerprint(mol, maxPath=radius, fpSize=fp_length)) for mol in mol_list])

            case "Estate":
                self.desc_array = np.array([(Fingerprinter.FingerprintMol(mol)[0]) for mol in mol_list])

            case "EstateIndices":
                self.desc_array = np.array([Fingerprinter.FingerprintMol(mol)[1] for mol in mol_list])

            case _:
                raise ValueError(f"Unsupported RDKit fingerprint type: {self.desc_type}")

        self.desc_array = self.desc_array.round(5)

    def save_results(self, save_path: Path | str, index_name: str = "name", fill_zero_row: str | None = None) -> None:
        desc_df = pd.DataFrame(self.desc_array, index=self.name_list)
        if self.desc_names is not None:
            desc_df.columns = [f"{self.rtype}_{name}" if self.rtype is not None else name for name in self.desc_names]
        if desc_df.empty:
            self.console.print("⚠️ No data to save. DataFrame is empty.", style="bold yellow")
            raise ValueError("No data to save. DataFrame is empty.")

        desc_df = desc_df.dropna(how="any", axis=1)

        if fill_zero_row is not None:
            desc_df.loc[fill_zero_row, :] = 0.0

        save_path = Path(save_path)
        if self.desc_type_to_filename:
            save_path = save_path.parent / Path(str(save_path.stem) + "_" + self.desc_type + save_path.suffix)
        if not save_path.parent.exists():
            save_path.parent.mkdir(parents=True)
        try:
            if save_path.suffix.lower() == ".csv":
                desc_df.index.name = index_name
                desc_df.to_csv(save_path, index=True)
                self.console.print(f"Results saved to CSV: {save_path}, data shape is {desc_df.shape}", style="bold green")

            elif save_path.suffix.lower() in [".xlsx"]:
                desc_df.index.name = index_name
                desc_df.to_excel(save_path, index=True)
                self.console.print(f"Results saved to Excel: {save_path}, data shape is {desc_df.shape}", style="bold green")

            else:
                self.console.print(f"🚨 Unsupported format: {save_path.suffix}. Supported formats: csv and xlsx", style="bold red")
                raise Exception(f"Unsupported format: {save_path.suffix}")

        except Exception as e:
            self.console.print(f"🚨 Failed to save results: {e}", style="bold red")
            raise


def calc_spoc_desc(
    smiles_list: list[str],
    save_path: Path | str,
    name_list: list[str] | None = None,
    fp_type: str = "RDKit",
    size: int = 1024,
    radius: int = 2,
    desc_type_to_filename: bool = True,
    index_name: str = "name",
    rtype: str | None = None,
    fill_zero_row: str | None = None,
) -> None:
    """Generate molecular descriptors based on fingerprint type.

    Args:
        smiles: SMILES strings for molecules
        fp_type: Type of fingerprint/descriptor to generate
        size: Size of fingerprint vector
        radius: Radius for circular fingerprints

    """
    if name_list is None:
        name_list = smiles_list
    else:
        if len(name_list) != len(smiles_list):
            raise ValueError("Length of name_list and smiles_list must be the same")
    spoc_desc = SPOCDescriptor(
        smiles_list=smiles_list, name_list=name_list, desc_type=fp_type, desc_type_to_filename=desc_type_to_filename, rtype=rtype
    )
    match fp_type:
        case "OneHot":
            spoc_desc.one_hot_descriptor()
        case "RDKit":
            spoc_desc.rdkit_descriptor()
        case fp if fp in ["ECFP", "ECFP0", "ECFP2", "ECFP4", "ECFP6", "ECFP8", "ECFP10"]:
            radius_by_type = {"ECFP": radius, "ECFP0": 0, "ECFP2": 1, "ECFP4": 2, "ECFP6": 3, "ECFP8": 4, "ECFP10": 5}
            spoc_desc.desc_type = "Morgan"
            spoc_desc.rdkit_fp_descriptor(radius=radius_by_type[fp], fp_length=size)
        case fp if fp in [
            "Avalon",
            "AtomPaires",
            "AtomPairs",
            "TopologicalTorsions",
            "MACCSKeys",
            "RDKitFP",
            "RDKitLinear",
            "LayeredFingerprint",
            "Morgan",
            "FeaturedMorgan",
            "Estate",
            "EstateIndices",
        ]:
            spoc_desc.rdkit_fp_descriptor(radius=radius, fp_length=size)

        case _:
            raise ValueError(f"Unsupported SPOC descriptor type: {fp_type}")

    spoc_desc.save_results(save_path, index_name=index_name, fill_zero_row=fill_zero_row)
