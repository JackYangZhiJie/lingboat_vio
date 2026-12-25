"""Allow launching the WebUI via ``python -m scripts.webui.backend``."""

from .server import main

if __name__ == "__main__":
    raise SystemExit(main())
