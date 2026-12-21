"""Shim so ENV=offers3 resolves (common.get_env imports prompts_<ENV>). See prompts_offers_v3.py."""
from prompts_offers_v3 import *  # noqa: F401,F403
from prompts_offers_v3 import _D, _base  # noqa: F401
