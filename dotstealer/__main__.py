"""Allow launching via `python -m dotstealer`."""

from .app import main

if __name__ == "__main__":
    raise SystemExit(main())
