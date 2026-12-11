"""Purpose: stand-ins for notebook-only libraries that some legacy scripts import.

Only used inside the one-job child process, so a server needs neither IPython nor matplotlib.
"""
import sys
from types import ModuleType
from unittest.mock import MagicMock


def stub_notebook_libraries() -> None:
    plot = MagicMock()
    plot.subplots.return_value = (MagicMock(), MagicMock())
    parent = ModuleType("matplotlib")
    parent.pyplot = plot
    sys.modules.update({"IPython": MagicMock(), "IPython.display": MagicMock(),
                        "matplotlib": parent, "matplotlib.pyplot": plot})
