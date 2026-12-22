# opencode (v2) → karspark

Use the stable `text` alias after checking the active release with `GET /v1/models`.
In the two-mode service, `text` and `deepseek-v4.1-flash` both select DeepSeek V4.1 Flash
and require owner/coding permission. Text is default. In content mode, a text call waits for the five-minute grace plus
model loading. Keep streaming/client deadlines long enough, or explicitly request text mode with the owner
key to skip grace. Content returns to text after 30 idle minutes. See [modes](../modes.md).

Add to `~/.config/opencode/opencode.jsonc` under `"providers"` (the key comes from the env var, never the file):

```json
"karspark": {
  "name": "karspark (DGX Spark)",
  "env": ["KARSPARK_API_KEY"],
  "package": "@opencode/ai/providers/openai-compatible",
  "settings": { "baseURL": "http://100.101.249.74:8080/v1" },
  "models": {
    "text": {
      "name": "DeepSeek V4.1 Flash (Spark)",
      "limit": { "context": 1048576, "output": 32768 },
      "capabilities": {
        "tools": true, "input": ["text"], "output": ["text"], "temperature": true
      }
    }
  }
}
```

and `"model": "karspark/text"` at the top level to make it the default.

Verify tool calls and streaming on the installed release before unattended use.
