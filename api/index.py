"""Vercel Serverless Function entrypoint for VeritasCredit FastAPI backend."""

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from api.server import app  # noqa: E402, F401
