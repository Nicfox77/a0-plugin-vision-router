"""Keep text-only vision projections compatible with stateful Responses."""

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.router import prepare_responses_call


class PrepareVisionResponsesState(Extension):
    def execute(self, call_data=None, **kwargs):
        if self.agent is not None:
            prepare_responses_call(self.agent, call_data)
