To generate the project documentation, install ``requirements.txt`` and run
``make html`` (or ``.\make.bat html`` on Windows) in this folder. Sphinx writes
the generated documentation to ``_build/html``.

The CI-equivalent strict build can be run from the repository root with:

``python -m sphinx -M html Docs Docs/_build -W --keep-going``

Open ``_build/html/index.html`` to view the documentation.
