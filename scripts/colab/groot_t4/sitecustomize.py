"""Auto-load the GR00T T4 patches (see groot_t4_patch.py) when GROOT_T4_PATCH=1.

Python imports `sitecustomize` at start-up from the first folder on sys.path that has one, so
putting this folder first on PYTHONPATH applies the patches to every process, including the
dataloader workers and the Isaac Sim rollout process.
"""

import os

if os.environ.get("GROOT_T4_PATCH") == "1":
    import groot_t4_patch

    groot_t4_patch.install()
