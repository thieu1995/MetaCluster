import struct

import pandas as pd
import pytest

from metacluster.utils.visualize_util import export_boxplot_figures, export_convergence_figures


@pytest.mark.parametrize("kind", ["boxplot", "convergence"])
def test_exports_without_browser(tmp_path, kind):
    args = {"save_path": tmp_path, "figure_size": (620, 480), "exts": (".png", ".pdf", ".svg", ".html")}
    if kind == "boxplot":
        df = pd.DataFrame({"optimizer": ["GWO", "GWO", "DE"], "SI": [0.5, 0.6, 0.7]})
        export_boxplot_figures(df, show_legend=False, show_mean_only=True, **args)
    else:
        df = pd.DataFrame({"GWO": [0.5, 0.6], "DE": [0.7, float("nan")]})
        export_convergence_figures(df, **args)
    png = (tmp_path / f"{kind}.png").read_bytes()
    assert png.startswith(b"\x89PNG")
    assert struct.unpack(">II", png[16:24]) == (620, 480)
    assert (tmp_path / f"{kind}.pdf").read_bytes().startswith(b"%PDF")
    assert "<svg" in (tmp_path / f"{kind}.svg").read_text()
    html = (tmp_path / f"{kind}.html").read_text()
    assert "<svg" in html and "<table" in html and "GWO" in html
    assert "<script" not in html
