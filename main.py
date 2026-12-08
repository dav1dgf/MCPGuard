"""MCPGuard entry point (kept for `python main.py`). See `python -m mcpguard --help`."""
import sys

from mcpguard.__main__ import main

if __name__ == "__main__":
    sys.exit(main(["serve", "--config", "config.yaml", *sys.argv[1:]]))
