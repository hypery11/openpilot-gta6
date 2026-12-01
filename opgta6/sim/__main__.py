"""uv run python -m opgta6.sim [--res 1280x720] [--camera chase|hood] [--show] ... (see --help for all options)"""

import sys

from .runner import main

sys.exit(main())
