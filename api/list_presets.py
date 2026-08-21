"""List vision-capable presets for the settings selector."""

from helpers.api import ApiHandler
from plugins._model_config.helpers.model_config import get_combined_presets


class ListPresets(ApiHandler):
    async def process(self, input: dict, request):
        del input, request
        presets = []
        for preset in get_combined_presets():
            chat = preset.get("chat") if isinstance(preset, dict) else None
            if not isinstance(chat, dict) or not chat.get("vision", False):
                continue
            presets.append(
                {
                    "name": str(preset.get("name") or ""),
                    "provider": str(chat.get("provider") or ""),
                    "model": str(chat.get("name") or ""),
                    "max_embeds": int(chat.get("max_embeds", 10) or 0),
                }
            )
        return {"presets": presets}

