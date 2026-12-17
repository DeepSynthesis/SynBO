from pathlib import Path
from synbo.descriptor import calc_spoc_desc

test_filepath = Path(__file__).parent / "descriptor"


def test_spoc_desc(tmp_path):
    smiles_list = ["CCO", "CCN", "CS(=O)C"]
    save_path = tmp_path / "spoc_desc_results.csv"
    for fp_type in [
        "OneHot",
        "RDKit",
        "RDKitFP",
        "RDKitLinear",
        "AtomPairs",
        "TopologicalTorsions",
        "MACCSKeys",
        "Morgan",
        "FeaturedMorgan",
        "Avalon",
        "LayeredFingerprint",
        "Estate",
        "EstateIndices",
    ]:
        calc_spoc_desc(smiles_list, save_path=save_path, fp_type=fp_type, desc_type_to_filename=True)
        out_file = tmp_path / f"spoc_desc_results_{fp_type}.csv"
        assert out_file.is_file()


if __name__ == "__main__":
    test_spoc_desc()
