"""Expose non-sensitive cache status for the settings UI."""

from helpers.api import ApiHandler
from usr.plugins.vision_router.helpers.cache import VisionCache


class Status(ApiHandler):
    async def process(self, input: dict, request):
        del input, request
        stats = VisionCache().stats()
        # The filesystem path is useful in logs but unnecessary in the browser.
        stats.pop("path", None)
        return {"ok": True, "cache": stats}

