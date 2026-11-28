import json
from prism.fem_cases import generate,geometry_text

def test_case_matrix(tmp_path):
    root=tmp_path/"cases"
    rows=generate(root)
    assert len(rows)==54
    assert len({r["case_id"] for r in rows})==54
    assert all(r["status"]=="PLANNED_NOT_SOLVED" for r in rows)
    assert len(list(root.glob("*.geo")))==54
    assert not json.loads((root/"case-manifest.json").read_text())["model_domain_validated"]

def test_shell_materials():
    text=geometry_text(58e6,.1,.01)
    assert "solid shell = surface and not cavity" in text
    assert text.count("#air ")==2
    assert "#metal -mur=1 -sig=58000000" in text
