# Current workflow

Notebook → executed checks → matching source → saved evidence/documentation.

01 collects the unchanged public CSV. 02 validates it. 03 creates the shared profile-group split. 04 explores training only. 05 fits preprocessing on training. 06 fits engineered-feature scaling on training. 07 compares baselines on validation. 08 retrains and selects candidates on validation. 12 exports and verifies ONNX. 09 performs final held-out evaluation. 10 explains the selected models and creates diagnostic plots. 11 records selected metadata; it does not select on test. 13 verifies the current schema using a temporary database. 14 verifies API inputs and real inference. 15 verifies source agreement, account/UI behavior and real-model integration.

The numbering follows the original project phase names. During a rebuild, export (12) must precede final deployed-format evaluation (09), and metadata recording (11) follows that evaluation. The complete reproducible source orchestration is `checks/reproduce.py --train`.

Run `python checks/check_notebook_sources.py` to check 16 exported source cells against their executed notebook definitions. Notebooks contain one current implementation each; current selected artifacts overwrite their canonical filenames.
