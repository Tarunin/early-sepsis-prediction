"""Command-line entry points for the sepsis-features pipeline.

Each module in this package exposes a ``main(argv=None) -> int`` function
suitable for both ``[project.scripts]`` (installed package) and the
numbered ``scripts/NN_*.py`` wrappers (local dev, no install needed).

Pipeline order (sequence matters — each stage reads the previous one's
outputs)::

    cli.build_cohort         # scripts/01_build_cohort.py
    cli.extract_vitals       # scripts/02_extract_vitals.py
    cli.extract_labs         # scripts/03_extract_labs.py
    cli.extract_radiology    # scripts/04_extract_radiology.py
    cli.extract_aggregates   # scripts/05_extract_aggregates.py
    cli.build_manifest       # scripts/06_build_manifest.py
"""
