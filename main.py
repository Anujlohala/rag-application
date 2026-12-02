"""Run the CLI from a checkout, even before an editable installation."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    from rag.cli import main
    main()
