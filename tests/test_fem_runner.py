import numpy as np
import pytest
from prism.fem_runner import plan_case,run_case

def test_plan_exact_frequency():
    c={"geometry":"sphere.geo","alpha_m":.01,"frequencies_hz":[1000000,100000]}
    p=plan_case(c)
    assert np.allclose(p["frequency_array"],2*np.pi*np.array([100000,1000000]))
    assert p["use_parallel"] is False
    with pytest.raises(PermissionError):
        run_case(c,"unused","unused")
    with pytest.raises(ValueError):
        plan_case(dict(c,geometry="../sphere.geo"))
