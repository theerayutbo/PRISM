import numpy as np
import pytest
from prism.material_benchmark import synthetic_dataset,feature_sets,benchmark

def test_grouped_demo():
    pytest.importorskip("sklearn")
    data=synthetic_dataset()
    result=benchmark(data)
    assert result["n_groups"]==72 and result["n_rows"]==288
    assert set(result["results"])=={"all","low","high"}
    for band in result["results"].values():
        assert len(band)==6
        for score in band.values():
            assert 0<=score["macro_f1"]<=1
            assert np.sum(score["confusion_matrix"])==288
    assert result["physical_accuracy_validated"] is False

def test_bad_reference():
    d=synthetic_dataset()
    d["raw"][:,:,1,:]=0
    with pytest.raises(ValueError,match="current reference"):
        feature_sets(d["raw"],d["tensor"])
