"""Safety-net restoration if prompt construction exits before projection."""

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.router import restore_history_media


class RestoreHistoryMedia(Extension):
    def execute(self, **kwargs):
        if self.agent is not None:
            restore_history_media(self.agent)

