import importlib.util
import sys

import numpy as np
import pandas as pd

from ded.scaffold import scaffold
from ded.signals import DT


def test_scaffold_generates_working_detector_and_tests(tmp_path):
    det, test = scaffold("hard_accel", "ah_f", 2.5, tmp_path)
    spec = importlib.util.spec_from_file_location("gen_det", det)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gen_det"] = mod          # dataclasses need the module registered
    spec.loader.exec_module(mod)
    x = np.zeros(300); x[100:140] = 3.75
    df = pd.DataFrame({"t": np.arange(300) * DT, "ah_f": x})
    assert len(mod.run(df, mod.HardAccelParams())) == 1
    compile(test.read_text(), str(test), "exec")   # generated tests are valid Python
