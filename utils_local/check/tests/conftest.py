import os
import sys

# ROOT = the folder that holds utils_local/ and shells/ (tests/ → check/ → utils_local/ → ROOT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
