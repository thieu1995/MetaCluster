import pandas as pd

from metacluster.utils.visualize_util import export_boxplot_figures, export_convergence_figures


def test_html_export(tmp_path):
    metrics = pd.DataFrame({"optimizer": ["GWO", "GWO"], "SI": [0.5, 0.6]})
    export_boxplot_figures(metrics, save_path=tmp_path, exts=(".html",))
    export_convergence_figures(metrics[["SI"]], save_path=tmp_path, exts=(".html",))
    for name in ("boxplot", "convergence"):
        assert "Plotly.newPlot" in (tmp_path / f"{name}.html").read_text()
