API Reference
=============

Main Optimizer
--------------

.. autoclass:: synbo.ReactionOptimizer
   :members:
   :undoc-members:
   :show-inheritance:

Descriptor Utilities
--------------------

.. autofunction:: synbo.descriptor.spoc_desc.calc_spoc_desc

.. autoclass:: synbo.descriptor.spoc_desc.SPOCDescriptor
   :members:
   :show-inheritance:

Data Loading Utilities
----------------------

.. autofunction:: synbo.utils.load_desc_dict

.. autofunction:: synbo.utils.load_condition_dict

.. autofunction:: synbo.utils.get_prev_rxn

Export Utilities
----------------

.. autofunction:: synbo.utils.export_data.save_df

.. autofunction:: synbo.utils.export_data.resave_output_results

Lower-Level Components
----------------------

These classes are useful when extending SynBO internals.

.. autoclass:: synbo.initialize.Initializer
   :members:
   :show-inheritance:

.. autoclass:: synbo.optimize.Optimizer
   :members:
   :show-inheritance:

.. autoclass:: synbo.algorithm.bo_core.DefaultBO
   :members:
   :show-inheritance:

