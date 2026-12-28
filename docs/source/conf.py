"""Sphinx configuration for local builds and Read the Docs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import metacluster

project = "MetaCluster"
author = "Thieu"
copyright = "2023–2026, Thieu"
release = metacluster.__version__
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.viewcode"]
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
autodoc_member_order = "bysource"
autodoc_default_options = {"exclude-members": "SUPPORT,estimator_class,problem_class,default_objective"}
