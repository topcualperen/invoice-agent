"""
Shared pytest setup.

agent.py creates the OpenAI client at import time, which fails without an API key.
A placeholder key lets the tests import it; no test sends a request to OpenAI.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "test-key-not-used")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
