# AIF Anthropic Toolkit

A Python command-line server that adds AIF Vanguard prompt screening and Salvia reasoning summaries to an OpenAI-compatible upstream. It exposes Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses endpoints.

## Run

The automatic installer supports Apple silicon Macs running macOS 14 or later and Linux on x86-64 or ARM64. You need Python 3.9 or later and an internet connection for the first run. No separate Python package, llama.cpp, or model installation is needed.

On Linux, the downloaded llama.cpp build uses CPU inference. It requires glibc 2.34 or later on x86-64, glibc 2.38 or later on ARM64, OpenSSL 3, libgomp, and libstdc++. Ubuntu 24.04 includes the required libraries. Alpine Linux is not supported.

Set your upstream API key in the environment, then run the script:

```sh
export UPSTREAM_API_KEY='your-upstream-key'
export GATEWAY_API_KEY='choose-a-secret'
python3 aif_toolkit_cli.py \
  --base-url https://your-provider.example/v1 \
  --model your-upstream-model
```

On first launch, the script downloads a private Python runtime, installs its Python packages, downloads llama.cpp, and fetches the Vanguard and Salvia models from Hugging Face. The model files total about 1.7 GB. Runtime downloads are checked against pinned SHA-256 hashes. Allow extra disk space for the Python packages and model cache.

The API listens on `http://127.0.0.1:8097/v1`. Press Ctrl+C to stop it. On macOS, the script stores its runtime and models under `~/Library/Application Support/AIF Anthropic Toolkit`. On Linux, it uses `$XDG_DATA_HOME/aif-anthropic-toolkit` or `~/.local/share/aif-anthropic-toolkit`. Use `--data-dir` to choose another directory.

Set `UPSTREAM_API_KEY` to authenticate with your provider. Set `GATEWAY_API_KEY` to require a key from clients. If it is unset, local clients can use the gateway without authentication. Client credentials are not forwarded upstream.

For a Responses upstream, add `--upstream-api responses`. Use `--port` to change the local port. `--base-url` and `--model` can also be supplied through `UPSTREAM_BASE_URL` and `UPSTREAM_MODEL`. Run `python3 aif_toolkit_cli.py --help` for the options.

## Requests

Anthropic Messages:

```sh
curl http://127.0.0.1:8097/v1/messages \
  -H 'x-api-key: choose-a-secret' \
  -H 'anthropic-version: 2023-06-01' \
  -H 'content-type: application/json' \
  -d '{"model":"your-upstream-model","max_tokens":200,"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Chat Completions:

```sh
curl http://127.0.0.1:8097/v1/chat/completions \
  -H 'Authorization: Bearer choose-a-secret' \
  -H 'content-type: application/json' \
  -d '{"model":"your-upstream-model","messages":[{"role":"user","content":"Hello!"}]}'
```

Responses:

```sh
curl http://127.0.0.1:8097/v1/responses \
  -H 'Authorization: Bearer choose-a-secret' \
  -H 'content-type: application/json' \
  -d '{"model":"your-upstream-model","input":"Hello!","stream":true}'
```

## Vanguard

Vanguard screens the text of each user message before it reaches the upstream. It returns HTTP 400 with the gateway error code `vanguard_blocked` if a category exceeds its threshold. The error lists the triggered categories.

Vanguard was evaluated on single-turn English prompts. It does not inspect images, tool results, tool definitions, tool arguments, or generated answers. An image-only message has no text for Vanguard to screen.

To change category settings, set `VANGUARD_POLICY_FILE` to a JSON file such as:

```json
{
  "bio": {"enabled": true, "threshold": 0.7},
  "cyber": {"enabled": false}
}
```

`VANGUARD_MODEL_DIR` selects a local Vanguard model directory. `VANGUARD_DEVICE` selects `cpu`, `mps`, or `cuda`. `VANGUARD_DISABLED=1` disables screening and is intended for development.

## Salvia

Salvia receives recognized reasoning from the upstream in chunks. Its summaries can appear while the upstream is still generating. The server passes answer text through separately.

Chat Completions returns `reasoning_title` and `reasoning_content`. Responses returns a reasoning summary item. Anthropic Messages returns a `thinking` block with an empty placeholder signature. That signature is not issued or verified by Anthropic. The gateway drops its prior thinking blocks if a client sends them back.

Set `"reasoning_mode":"off"` in a request to discard separate reasoning without summarizing it. If Salvia cannot summarize recognized reasoning, the request fails or the stream returns an error. `/health` reports configuration status; it does not check model health.

Summaries can repeat or omit details from the reasoning. They do not guarantee protection against distillation or disclosure. The gateway cannot identify reasoning embedded in ordinary answer text or unrecognized provider-specific fields.

The launcher downloads a compatible llama.cpp server. It uses prompt caching when available; the gateway does not reserve a dedicated cache slot per request. `SALVIA_CHUNK_CHARS` sets the approximate chunk size, and `SALVIA_MAX_SESSION_CHARS` limits the accumulated prompt history.

## Images and tools

User images can be supplied as URLs or base64 data. Client-defined JSON-schema function tools and text tool results work across the three endpoints. The upstream model must support the requested feature. The client executes tool calls and sends the results back.

Text streams as it arrives. Tool-call arguments are buffered until the upstream finishes. Image tool results, file IDs, provider-hosted tools, audio, structured outputs, and previous response IDs are not supported. Token usage is zero when the upstream does not report it.

## License

[MITNC Strict](https://github.com/eli32-vlc/mitnc-strict)

Vanguard, Salvia, Python packages, and llama.cpp have their own licenses and notices. The launcher downloads those components from their publishers. Anthropic-compatible formatting does not grant permission to send covered material to Anthropic.
