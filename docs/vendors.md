# Vendors

The hub can send requests to Anthropic (Claude), Google (Gemini), DeepSeek and Moonshot (Kimi) as well as to the
lab's own nodes. Apps keep
speaking OpenAI's API to the hub; the hub calls each vendor through its own API, and records the tokens and the cost.

A request goes to a vendor only when it names one: `claude/claude-opus-5-6`, `gemini/gemini-3.6-flash`. A bare name
or `local/...` never leaves the lab.

## Adding an account

```bash
.venv/bin/python -m homelab_ai hub add-vendor claude --kind anthropic
.venv/bin/python -m homelab_ai hub add-vendor gemini --kind gemini --parallel 8
.venv/bin/python -m homelab_ai hub add-vendor deepseek --kind deepseek
.venv/bin/python -m homelab_ai hub add-vendor kimi --kind kimi
```

Or several at once, each key asked for in turn; from another machine, `HOMELAB_HUB` runs it on the hub over ssh:

```bash
scripts/add-vendor.sh claude gemini deepseek kimi       # the kind comes from the name; work=anthropic for others
HOMELAB_HUB=user@hub-host scripts/add-vendor.sh kimi
```

The key is asked for (or read from stdin), checked by listing the vendor's models, which costs nothing, and kept
encrypted in the database like the nodes' keys. The name is what apps put before the model, so an account called
`claude` serves `claude/<model>`. Names are shared with the nodes, and `local` is taken.

| Command | |
|---|---|
| `hub add-vendor NAME --kind anthropic\|gemini\|deepseek\|kimi [--parallel N] [--base-url URL]` | Adds an account, or gives it a new key. `--parallel`: requests at once (default 4); more wait in the queue |
| `hub vendors` | The accounts, whether each takes its key, and the balance of the prepaid ones (DeepSeek, Kimi) |
| `hub set-vendor NAME --disable` / `--enable` / `--parallel N` | |
| `hub remove-vendor NAME` | |

The hub lists each account's models once an hour. `/hub/status` shows the accounts with the nodes (`"vendor":
"anthropic"`); an account whose key is refused is down, with the vendor's reason.

## App keys and vendors

A key reaches a vendor only when its models name it. A key made without `--model` may use every local model and no
vendor's:

```bash
.venv/bin/python -m homelab_ai app new open-webui --model 'local/*' --model 'claude/*' --usd-per-month 20
.venv/bin/python -m homelab_ai app new mail-sorter --model 'gemini/gemini-3.6-flash' --usd-per-day 1
```

`--usd-per-day` and `--usd-per-month` cap what the key spends on vendors, by UTC day and month. A key with a cap
gets `429` (`spending_cap`) once it has spent it, and `403` (`no_price`) for a model whose price the hub doesn't know,
since it couldn't keep the cap. Requests that are running when the cap is reached still finish, so a key can go a
little over.

## Prices

The hub knows the prices of current Claude and Gemini models (USD per million tokens), with the date each applies
from, so old requests keep the cost they had. Each request's cost is in `requests.cost_usd`:

```
(prompt - cached - cache writes) x input + cached x cache read + cache writes x cache write + completion x output
```

Thinking counts as output. Some models cost more for long prompts (Claude Haiku 5.5 past 100,000 tokens, Gemini 3.1
Pro past 200,000), for the whole request. A model's id with a date at the end (`claude-haiku-4-5-20251001`) has the
price of the id without it.

```bash
.venv/bin/python -m homelab_ai hub prices --kind gemini
.venv/bin/python -m homelab_ai hub set-price anthropic claude-opus-5-7 --input 4 --output 20 --cache-read 0.2 \
    --cache-write 5 --cache-write-1h 8 --from 2027-02-01
.venv/bin/python -m homelab_ai hub usage --days 30
```

DeepSeek charges twice its off-peak prices at peak hours, 01:00-04:00 and 06:00-10:00 UTC on weekdays. A price row
can say so (`--peak-hours '1-5 01:00-04:00 06:00-10:00' --peak-factor 2`); DeepSeek's Chinese public holidays are
off-peak, which the hub doesn't know, so on those days its costs come out a little high.

Kimi's docs gave the full price of `kimi-k3.2-flash` only (its cache writes are counted at the input price). Add
the others from [Kimi's pricing page](https://platform.kimi.ai/docs/pricing/chat) with `hub set-price kimi ...`;
until then their cost is empty, and keys with a spending cap can't use them.

Prices change: check [Anthropic's](https://platform.claude.com/docs/en/about-claude/pricing) and
[Google's](https://aistudio.google.com/docs/pricing), [DeepSeek's](https://api-docs.deepseek.com/quick_start/pricing)
and Kimi's pages now and then, and add a row with `--from` when one
changes. A model with no price has an empty cost. A new release of the hub adds the prices it knows when it starts,
and leaves rows that are there alone.

## What is translated

### Claude and Gemini

| OpenAI's request | Anthropic | Gemini |
|---|---|---|
| `system` / `developer` messages | `system` | `systemInstruction` |
| text and image parts | text and image blocks (`data:` URLs, or `https://` URLs) | text and `inlineData` (only `data:` URLs) |
| `tools`, `tool_calls`, `tool` messages | tools, `tool_use`, `tool_result` | `functionDeclarations`, `functionCall`, `functionResponse` |
| `tool_choice` | `auto` / `none` / `required` (`any`) / a function (`tool`) | `functionCallingConfig` modes |
| `response_format` | `output_config.format` (json_schema) | `responseMimeType`, `responseJsonSchema` |
| `reasoning_effort` | `output_config.effort` | `thinkingConfig.thinkingLevel` |
| `max_tokens` | `max_tokens` (default: the model's limit, at most 32,000) | `maxOutputTokens` |
| `temperature`, `top_p` | left out: Anthropic's API version 2026-10-21 refuses them | passed on |
| `stop` | `stop_sequences` | `stopSequences` |
| `/v1/embeddings` | none: Anthropic has no embedding models | `batchEmbedContents` |

The hub always streams from the vendor, so a long reply can't time out; an app that didn't ask for a stream gets one
reply. The model's thinking, when it shows any, comes back as `reasoning_content`.

Things to know:

- **Claude's thinking isn't sent back.** OpenAI's format has no place for thinking blocks and their signatures, so
  every earlier turn goes back without them; leaving all of them out is allowed (leaving out only some isn't). Claude
  then answers without the reasoning of earlier turns, which matters most in long tool loops.
- **Prompt caching** is on for Claude (the request's automatic `cache_control`), so a conversation's earlier turns
  are read from the cache on the next turn, at a tenth or less of the input price. Writing the cache costs 1.25 times
  the input price; prompts shorter than the model's minimum aren't cached.
- **Gemini's thought signatures** travel in the tool call ids (`call_<random>.<signature>`): apps send tool call ids
  back as they got them, and Gemini needs each call's signature back.
- **The `user` field** is not passed on: apps put names or e-mail addresses there.
- **Errors** come back in OpenAI's form with the vendor's status (Anthropic's `529 overloaded` as `503`) and its
  `Retry-After`. A reply that stops in the middle is recorded as `502`.
- `/v1/completions` (prompt in, text out) isn't served for vendors: use `/v1/chat/completions`.

### DeepSeek and Kimi

Their APIs are OpenAI's already, so a request goes on nearly as it came, and the reply's chunks come back as the
vendor sent them. What the hub changes:

| | DeepSeek | Kimi |
|---|---|---|
| `max_completion_tokens` / `max_tokens` | sent as `max_tokens` | sent as `max_completion_tokens` |
| `reasoning_effort` | passed on: `none` turns thinking off | the K3 models always think; when the app doesn't say, the hub asks for `high` (Kimi's own default is `max`, which costs the most). Models before K3.2 take `low`, `high` and `max`, so `medium` becomes `high` |
| `temperature`, `top_p`, `n`, penalties | passed on (they do nothing while it thinks) | left out for the K3 models, which refuse anything but their fixed values |
| `stop` | passed on | at most 5, or `400` |
| images | `deepseek-flash` only | only as `data:` URLs, or `400` |
| `/v1/embeddings` | none | none |

- **Earlier reasoning goes back.** DeepSeek refuses a request with tools (`400`) when an earlier reply's
  `reasoning_content` is missing, and Kimi asks for every reply back as it came. Many apps drop it, so the hub keeps
  each reply's reasoning for an hour and puts it back into an assistant turn that comes without it. It finds the turn
  by its tool call ids, or else by its text. The reasoning is kept in memory only, per app key: another app never
  gets it.
- With thinking on, DeepSeek refuses `tool_choice: "required"` or a named function: the app turns thinking off
  (`reasoning_effort: "none"`) to use them.
- A balance that has run out comes back as DeepSeek's `402`, or Kimi's `429` with type
  `exceeded_current_quota_error`.
- Both companies are in China. A key reaches them only when its models name the account (`--model 'deepseek/*'`),
  so choose which apps' data may go there.
