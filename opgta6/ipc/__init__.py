"""Inter-process communication: the shared-memory frame ring and local UDP (same code as rpbridge's Python client)."""

from .instance import add_controller_patterns

# This project's controller programs (stopped when another controller takes over) and its simulator
# (owns the command port like rpbridge does, so it is never stopped).
add_controller_patterns(controllers=(r"opgta6[./]app", r"opbridge/run\.py"), never=(r"opgta6\.sim",))
