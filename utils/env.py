from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    """Populate `os.environ` from `.env` then `.env.shared`.

    Precedence (highest first): shell env > `.env` (personal) > `.env.shared`
    (team-wide). Both files are loaded with `override=False` so already-set
    variables are preserved; loading `.env` *first* lets it shadow values
    from `.env.shared`.
    """
    load_dotenv(ROOT / ".env", override=False)
    load_dotenv(ROOT / ".env.shared", override=False)
