"""Allow running the package via ``python -m llm_quant_bench``."""

import sys

from llm_quant_bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
