import sys
import pathlib
import re


# -- Path setup --------------------------------------------------------------
here = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, (here / "../../pyrsktools").name)

# -- Project information -----------------------------------------------------

project = "pyRSKtools"
copyright = "2026, RBR"
author = "RBR"
version = re.search(
    r'__version__ = "(.+?)"', (here / "../../pyrsktools/__init__.py").read_text("utf8")
).group(1)
release = version

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_toolbox.collapse",
    "sphinx_paramlinks",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

# -- Options for HTML output -------------------------------------------------

# Restyle on the Furo theme per RBR's official Visual Style Guide (RSKTOOLS-478;
# Confluence MRK "Visual style guide"). Palette: RBR red #BA0C2F, dark gray
# #464646, light gray #D3D3D3, near-black #27251F, white. Typeface: Frutiger LT
# Std (licensed; not web-embeddable) with a humanist sans-serif web fallback
# (Source Sans 3) per the guide's web-safe rule.
_RBR_RED = "#BA0C2F"
_RBR_RED_DARK = "#E8556E"  # lifted for contrast on the near-black dark theme
_RBR_DARKGRAY = "#464646"
_RBR_LIGHTGRAY = "#D3D3D3"
_RBR_NEARBLACK = "#27251F"
_RBR_FONT = (
    "'Frutiger LT Std', 'Frutiger', 'Source Sans 3', -apple-system, "
    "BlinkMacSystemFont, 'Segoe UI', sans-serif"
)
_RBR_MONO = "'IBM Plex Mono', ui-monospace, 'SFMono-Regular', monospace"

html_theme = "furo"
html_title = f"pyRSKtools {release}"
html_favicon = "img/favicon.ico"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_show_sourcelink = False
html_show_sphinx = False  # drop the "Made with Sphinx" footer attribution

html_theme_options = {
    "light_logo": "RBR.png",
    "dark_logo": "RBR-white.png",
    "sidebar_hide_name": False,
    "light_css_variables": {
        "color-brand-primary": _RBR_RED,
        "color-brand-content": _RBR_RED,
        "color-brand-visited": _RBR_RED,
        "color-foreground-primary": _RBR_NEARBLACK,
        "color-foreground-secondary": _RBR_DARKGRAY,
        "color-background-border": _RBR_LIGHTGRAY,
        "font-stack": _RBR_FONT,
        "font-stack--monospace": _RBR_MONO,
    },
    "dark_css_variables": {
        "color-brand-primary": _RBR_RED_DARK,
        "color-brand-content": _RBR_RED_DARK,
        "color-brand-visited": _RBR_RED_DARK,
        "color-background-primary": _RBR_NEARBLACK,
        "color-background-secondary": "#1F1D18",
        "color-foreground-primary": "#F4F3F1",
        "color-foreground-secondary": _RBR_LIGHTGRAY,
        "color-background-border": _RBR_DARKGRAY,
        "font-stack": _RBR_FONT,
        "font-stack--monospace": _RBR_MONO,
    },
}


# -- Options for autodoc  -------------------------------------------------
autodoc_typehints_format = "short"
# Render these type aliases by name instead of expanding them in signatures.
# Without this, ``Vector`` (= numpy.typing.ArrayLike) explodes into its full
# union and ``NDArray`` into ``ndarray[Any, dtype[ScalarType]]``. Requires the
# annotated modules to use ``from __future__ import annotations``.
autodoc_type_aliases = {
    "Vector": "Vector",
    "npt.NDArray": "NDArray",
    "NDArray": "NDArray",
}
autoclass_content = "both"
autodoc_member_order = "bysource"
autodoc_preserve_defaults = True
napoleon_use_rtype = False
