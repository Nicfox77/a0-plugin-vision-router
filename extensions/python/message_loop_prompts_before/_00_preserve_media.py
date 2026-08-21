"""Keep canonical image blocks available until Vision Router projects them."""

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.router import preserve_history_media


class PreserveHistoryMedia(Extension):
    def execute(self, **kwargs):
        if self.agent is not None:
            preserve_history_media(self.agent)

