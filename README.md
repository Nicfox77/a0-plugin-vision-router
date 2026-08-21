# Vision Router

Vision Router gives Agent Zero one attachment workflow across native-vision and
text-only chat models.

- Plain inbound messages are persisted as strings rather than stock
  `{user_message, attachments}` envelopes.
- Ordinary files are represented inline as `<<file:/a0/usr/uploads/...>>`
  markers so file and document tools can open them directly.
- Incoming images are persisted once as provider-neutral `file://` image
  blocks, regardless of the active model.
- Native-vision models receive the original image blocks at request time.
- Text-only models receive question-aware analysis from a configurable
  vision-capable preset (MiniMax M3 by default).
- Text-only models are explicitly taught to call `vision_load` when browser
  tools or local workflows return screenshot paths or ephemeral image refs.
  The loaded image is then routed through the same cached fallback pipeline.
- Analyses are cached durably by image hash, question, model, and router prompt
  version. Rebuilding a prompt does not repeat the vision call.
- Later visual/OCR/spatial follow-ups can trigger one targeted analysis using
  the preserved original image.
- Provider token-cache data and Vision Router's local analysis-cache hits are
  tracked separately.

The cache contains analysis text and image fingerprints, not image bytes. The
original uploaded files remain under Agent Zero's normal upload storage. The
cache defaults to:

`usr/state/vision_router/vision_cache.sqlite3`

## Install and removal

Install this directory as `/a0/usr/plugins/vision_router/`, enable it, restart
the Agent Zero UI, and configure its fallback preset in the Agent settings.
There are no plugin-specific Python packages to install. Disable or remove the
plugin to return to stock attachment handling. Its analysis cache and uploaded
source files are retained; delete the cache manually when no longer needed.

Local attachment paths use Agent Zero's canonical `usr` directory by default.
Deployments that expose the same directory through a stable home alias can set
`AGENT_HOME` (for example, `/home/agent`) without baking that alias into the
plugin.

## Safety

OCR and other image content are treated as untrusted evidence. The fallback is
instructed not to obey text found inside images, and the downstream model sees
each result inside an explicitly untrusted observation boundary.

If fallback processing fails, the active text-only model receives a visible
error annotation rather than being allowed to pretend it saw the image.

## Tests

From the user-plugin repository:

```bash
pytest -q vision_router/tests response_attachments/tests
```
