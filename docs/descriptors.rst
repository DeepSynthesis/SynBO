Descriptors
===========

Automatic RDKit Descriptors
---------------------------

Use ``synbo.descriptor.calc_spoc_desc`` when a reaction-space CSV contains SMILES strings:

.. code-block:: python

    import pandas as pd
    from synbo.descriptor import calc_spoc_desc

    df = pd.read_csv("examples/rxn_space/solvent.csv")
    calc_spoc_desc(
        smiles_list=df["SMILES"].tolist(),
        name_list=df["name"].tolist(),
        save_path="examples/descriptors/solvent.csv",
        fp_type="RDKit",
        desc_type_to_filename=True,
        index_name="name",
    )

The output file is named from the save path stem and descriptor type, for example
``examples/descriptors/solvent_RDKit.csv``.

Supported Descriptor Types
--------------------------

The descriptor module supports:

* ``RDKit`` molecular descriptors
* ``RDKitFP`` and ``RDKitLinear``
* ``Morgan``, ``FeaturedMorgan``, and ``ECFP`` (``ECFP0``–``ECFP10``)
* ``MACCSKeys``
* ``Avalon``
* ``LayeredFingerprint``
* ``AtomPairs`` (and legacy ``AtomPaires``)
* ``TopologicalTorsions``
* ``Estate`` and ``EstateIndices``
* ``OneHot``

Invalid SMILES
--------------

One invalid SMILES entry is allowed and is written as a zero-filled descriptor
row. This is useful for explicit options such as ``no_base`` or
``no_additive``. More than one invalid SMILES entry is treated as input data
that should be corrected.

Loading Descriptor Dictionaries
-------------------------------

.. code-block:: python

    from synbo.utils import load_desc_dict

    desc_dict, condition_dict = load_desc_dict(
        reagent_types=["alkali", "solvent"],
        desc_dir="examples/descriptors",
        name_suffix="_RDKit",
        index_col="name",
        return_condition_dict=True,
    )

``condition_dict`` is derived from descriptor indices, so descriptor names and
batch-file condition values stay aligned.

OneHot Fallback
---------------

If no descriptor dictionary is supplied:

.. code-block:: python

    optimizer.load_desc()

SynBO creates OneHot descriptors from the loaded reaction space.

