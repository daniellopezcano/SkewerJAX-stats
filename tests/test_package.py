"""The package as a whole: the import graph (the statistics import SkewerJAX-core's ``core`` at most, never its gas
sources), the pipeline of this repository (``dag.STATS_DAG``) against the code and the README, and the notebooks (their
names and numbers in the documentation, markdown math, outputs cleared, the kernel)."""

import ast
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import skewerjax_stats
from skewerjax_stats import dag

PKG = Path(skewerjax_stats.__file__).resolve().parent
REPO = PKG.parent
FIGURES = {"plotting.py", "dag.py"}  # the figures and the architecture may use the gas sources and SkewerJAX-core's utils


def _imports(source: str) -> set:
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module)
    return found


def test_the_statistics_import_core_at_most():
    """Every module of the statistics (not the figures) imports ``skewerjax.core`` and ``skewerjax.config`` at most from
    SkewerJAX-core, and nothing from the other siblings (static, also the imports inside functions)."""
    bad = []
    for f in sorted(PKG.glob("*.py")):
        mods = _imports(f.read_text())
        if any(m.split(".")[0] in ("skewerjax_fs", "skewerjax_convergence") for m in mods):
            bad.append(f"{f.name} imports a sibling repository")
        if f.name not in FIGURES:
            sub = {m.split(".")[1] for m in mods if m.startswith("skewerjax.")}
            if sub - {"core", "config"}:
                bad.append(f"{f.name} imports skewerjax.{sorted(sub - {'core', 'config'})}")
    assert not bad, "\n".join(bad)


def test_importing_the_statistics_loads_no_gas_source():
    code = "import sys, skewerjax_stats; print(sorted({m.split('.')[1] for m in sys.modules if m.startswith('skewerjax.')}))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert "simulations" not in out and "utils" not in out, out


def _resolve(qualified: str):
    mod, _, name = qualified.partition(":")
    m = importlib.import_module(mod)
    return getattr(m, name) if name else m


def test_the_dag_names_what_exists():
    spec = dag.STATS_DAG
    for k, n in spec.nodes.items():
        mods = [m.strip() for m in n.module.split(",")]
        for m in mods:
            _resolve(m)
        for a in (a.strip() for a in n.api.split(",")):
            assert any(hasattr(_resolve(m), a) for m in mods), (k, a)
        assert k in spec.grid and (n.realm in spec.realms or n.realm == "external"), k
    for e in spec.edges:
        assert e.a in spec.nodes and e.b in spec.nodes, e
        for i in e.impl:
            _resolve(i)
    for k, nbs in spec.notebooks.items():
        for nb in nbs.split(", "):
            assert list((REPO / "notebooks").glob(f"{nb}_*.ipynb")), (k, nb)


def test_the_readme_diagrams_are_the_specification():
    readme = (REPO / "README.md").read_text()
    from skewerjax.utils.dag import readme_block

    for marker, text in dag.readme_blocks().items():
        assert readme_block(readme, marker) == text.strip(), f"README block {marker!r} is out of date (dag.readme_blocks())"


def test_the_dag_figure():
    import matplotlib

    matplotlib.use("Agg")
    from skewerjax.utils.plotting import check_fonts, use_style

    from skewerjax_stats.plotting import plot_dag

    use_style()
    fig, _ = plot_dag(("tau", "overflux", "stats_1d"))
    assert check_fonts(fig) == []
    with pytest.raises(ValueError, match="unknown ingredients"):
        plot_dag(("fake_spectra",))


def test_the_notebooks_are_named_as_documented():
    """The README's table lists the notebooks on disk, every notebook name written anywhere exists, each notebook's title
    starts with its number, and ``dag.STATS_DAG`` lists the notebooks that make each call."""
    files = {p.stem: json.loads(p.read_text()) for p in (REPO / "notebooks").glob("*.ipynb")}
    readme = (REPO / "README.md").read_text()
    assert sorted(re.findall(r"^\| `(\d\d_\w+)` \|", readme, flags=re.M)) == sorted(files)
    sources = {f: f.read_text() for f in (*PKG.glob("*.py"), *REPO.glob("docs/*.md"), REPO / "README.md")}
    sources |= {REPO / f"{n}.ipynb": "".join("".join(c["source"]) for c in nb["cells"]) for n, nb in files.items()}
    for f, text in sources.items():
        named = set(re.findall(r"\b(0\d_(?:quickstart|field|skewer)_statistics(?:_toy|_tng)?|00_quickstart_statistics)\b", text))
        assert named <= set(files), (f.name, named - set(files))
    for name, nb in files.items():
        assert "".join(nb["cells"][0]["source"]).startswith(f"# {name[:2]} · "), name
        code = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        for key, call in (
            ("field_stats", "field_statistics("),
            ("overflux", "ensemble_mean_transmissions("),
            ("samplers", "ToyBoxes("),
        ):
            if call in code:
                assert name[:2] in dag.STATS_DAG.notebooks[key].split(", "), (name, key)


def test_the_notebooks_markdown_math():
    from markdown_math import check_notebook

    notebooks = sorted((REPO / "notebooks").glob("*.ipynb"))
    assert notebooks
    bad = [f"{p.name} cell {i}: {s}" for p in notebooks for i, s in check_notebook(str(p))]
    assert not bad, "\n".join(bad)


def test_the_notebooks_are_clean():
    for p in sorted((REPO / "notebooks").glob("*.ipynb")):
        nb = json.loads(p.read_text())
        assert nb["metadata"]["kernelspec"]["name"] == "sjx-stats", p.name
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                assert c["outputs"] == [] and c["execution_count"] is None, (p.name, c.get("id"))


def test_the_notebooks_save_every_figure():
    """Each ``plt.show()`` follows a ``save(...)``, under names of their own, in the folder of the notebook."""
    for p in sorted((REPO / "notebooks").glob("*.ipynb")):
        cells = json.loads(p.read_text())["cells"]
        code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        assert f'save = figure_saver("figures/{p.stem}")' in code, p.name
        saved = re.findall(r"^[^#\n]*\bsave\((.+)\)(?:;|\n) *plt\.show\(\)", code, flags=re.M)
        assert saved and len(saved) == len(re.findall(r"^[^#\n]*plt\.show\(\)", code, flags=re.M)), p.name
        assert len(set(saved)) == len(saved), p.name
