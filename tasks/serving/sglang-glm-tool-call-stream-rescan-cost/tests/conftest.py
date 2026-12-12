# Loaded by pytest before the test modules, so before anything imports sglang.
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import regex_accounting  # noqa: E402

regex_accounting.install()
