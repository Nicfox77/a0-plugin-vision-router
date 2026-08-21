"""Explain fallback evidence boundaries to the active assistant."""

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.router import plugin_config, system_instruction


class VisionRouterSystemPrompt(Extension):
    def execute(self, system_prompt=None, **kwargs):
        if (
            self.agent is not None
            and isinstance(system_prompt, list)
            and plugin_config(self.agent)["enabled"]
        ):
            system_prompt.append(system_instruction(self.agent))
