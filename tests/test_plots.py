"""Figure helpers."""

import re
import subprocess
import sys

import pytest

from reactions import plots


@pytest.fixture
def pyplot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yield plt
    plt.close("all")


def test_palette_is_eight_distinct_hex_colours():
    assert len(plots.COLORS) == 8
    assert len(set(plots.COLORS)) == 8
    assert all(re.fullmatch(r"#[0-9a-f]{6}", colour) for colour in plots.COLORS)


def test_importing_the_module_does_not_load_matplotlib():
    # A fresh interpreter, so matplotlib loaded elsewhere in the tests cannot hide it.
    code = "import sys, reactions.plots; print('matplotlib' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"


def test_setup_figure_styles_its_axes(pyplot):
    figure, ax = plots.setup_figure()
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert all(line.get_visible() for line in ax.get_xgridlines())
    assert ax.get_axisbelow() is True


def test_lines_take_the_palette_in_order(pyplot):
    figure, ax = plots.setup_figure()
    lines = [ax.plot([0.0, 1.0], [k, k])[0] for k in range(3)]
    assert [line.get_color() for line in lines] == plots.COLORS[:3]


def test_setup_figure_with_several_panels(pyplot):
    figure, axes = plots.setup_figure(2, 3)
    assert axes.shape == (2, 3)
    assert tuple(figure.get_size_inches()) == pytest.approx((6.4 * 3, 4.0 * 2))
    for ax in axes.flat:
        assert ax.plot([0.0, 1.0])[0].get_color() == plots.COLORS[0]
