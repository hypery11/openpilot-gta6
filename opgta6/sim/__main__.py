"""uv run python -m opgta6.sim [--res 1280x720] [--camera chase|hood] [--show] …（完整參數見 --help）"""

import sys

from .runner import main

sys.exit(main())
