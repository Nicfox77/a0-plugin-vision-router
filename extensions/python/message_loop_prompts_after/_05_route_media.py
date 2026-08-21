"""Project canonical image history for the active model capability."""

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.router import (
    restore_history_media,
    route_prompt_history,
)


class RoutePromptMedia(Extension):
    async def execute(self, loop_data=None, **kwargs):
        if self.agent is None or loop_data is None:
            return
        try:
            await route_prompt_history(self.agent, loop_data)
        finally:
            restore_history_media(self.agent)

