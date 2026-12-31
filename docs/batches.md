# Batches

For work that doesn't need an answer now, such as embedding a library of books, summarising the day's mail, or
tagging a thousand notes. The hub takes the whole job, keeps it in its database, and sends the requests to the nodes
when they have time: behind every interactive request, a few at a time. It works like OpenAI's Batch API, so OpenAI's
libraries can be used as they are.

## How an app uses it

1. **Write the requests to a `.jsonl` file**, one request on each line:

   ```json
   {"custom_id": "book-1-page-1", "method": "POST", "url": "/v1/embeddings", "body": {"model": "local/nomic-embed-text", "input": "..."}}
   {"custom_id": "book-1-page-2", "method": "POST", "url": "/v1/embeddings", "body": {"model": "local/nomic-embed-text", "input": "..."}}
   ```

   - **`custom_id`:** must differ on every line. The replies come back under it, not always in order.
   - **`url`:** the batch's endpoint, the same on every line: `/v1/chat/completions`, `/v1/completions` or
     `/v1/embeddings`.
   - **`body`:** what the app would send to that address. Any model the key may use works, a vendor's too.
     `stream` is ignored.

2. **Upload the file and make the batch from it:**

   ```python
   from openai import OpenAI
   client = OpenAI(base_url="https://ai.example.com/v1", api_key="hla_...")

   file = client.files.create(file=open("pages.jsonl", "rb"), purpose="batch")
   batch = client.batches.create(input_file_id=file.id, endpoint="/v1/embeddings", completion_window="24h")
   ```

3. **Check on it now and then.** Then fetch the replies:

   ```python
   batch = client.batches.retrieve(batch.id)   # status, request_counts
   if batch.status == "completed":
       for line in client.files.content(batch.output_file_id).text.splitlines():
           ...  # {"custom_id": ..., "response": {"status_code": 200, "body": {...}}, "error": null}
   ```

   Requests that failed are in `error_file_id`, in the same form. Their `error` says why, and `response` holds the
   node's or vendor's answer when there was one.

With curl:

```bash
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/files -F purpose=batch -F file=@pages.jsonl
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/batches \
     -d '{"input_file_id": "file-...", "endpoint": "/v1/embeddings", "completion_window": "24h"}'
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/batches/batch_...
curl -H "Authorization: Bearer hla_..." https://ai.example.com/v1/files/file-.../content
```

Each app key sees only its own files and batches.

## What happens to a batch

| Status | |
|---|---|
| `failed` | The input file was refused when the batch was made: `errors` lists the lines and what is wrong with them. Nothing was sent |
| `in_progress` | Its requests are being sent |
| `completed` | Every request has its answer: `output_file_id` and, if any failed, `error_file_id` |
| `expired` | The completion window ended first. The answers so far are in the output file; the requests never sent are in the error file, as `batch_expired` |
| `cancelling`, `cancelled` | `POST /v1/batches/{id}/cancel` (or `hub cancel-batch ID`). Requests already on their way finish and are in the output file; the rest aren't sent |

The input file is checked when the batch is made, so a mistake shows at once:

- Every line must be JSON with a `custom_id` used only once, `POST`, the batch's `url`, and a `body` with a `model`.
- A batch takes up to 50,000 requests, in a file of up to `max_file_mb`.

`completion_window` is `24h` with OpenAI. The hub takes any number of hours up to `168h` (a week), because a board's
NPU working through a long job needs time.

## How the hub runs them

- **Interactive requests go first.** A batch's request waits in the [queue](hub.md#the-queue) behind every
  interactive one. Interactive keys never get `429` because a batch is waiting: batch requests don't count towards
  `max_waiting`. A batch request that is already running on a node finishes first, so on a node with a single slot
  (an RK3588's NPU) an app may wait for one batch request.
- **A few at a time.** At most `batch_parallel` requests are on their way at once, across all batches, and no more
  for one model than the nodes that have it have slots. So a long job for the NPU doesn't hold up another batch's
  embeddings on other boards. The oldest batch goes first.
- **In set hours.** With `batch_window: "22:00-07:00"`, new batch requests start only at night, in the hub machine's
  time. A batch still runs out of time at the end of its completion window, so make the window long enough.
- **Tried again.** A request that can't run yet waits and is tried again later, until the window ends:
  - no node that has its model is up;
  - every node stays busy for five minutes;
  - the key is over its requests per minute or requests at once;
  - its model is unknown while a node is down (the model may be on that node).

  A node's or vendor's `429` or `5xx` is tried three times. Any other refusal is an answer and goes to the error file:
  a model the key may not use, a spending cap, or a `400` from the node.
- **After a restart.** The requests are in the database, so the batches carry on after the hub restarts. A request
  that was on its way then is sent again, and so is paid for twice if it went to a vendor.

Each request is recorded in `requests` like any other, with the batch's id in `batch_id`. It counts towards the key's
limits and spending cap like any other request.

```bash
.venv/bin/python -m homelab_ai hub batches          # every app's batches
.venv/bin/python -m homelab_ai hub cancel-batch batch_...
psql homelab_ai -c "SELECT model, count(*), sum(cost_usd) FROM requests WHERE batch_id = 'batch_...' GROUP BY 1"
```

## Where it is kept

Uploaded files stay until the app deletes them (`DELETE /v1/files/{id}`). A batch's own copy of its requests is
deleted once its output files are made. Output and error files are kept for `batch_keep_days` (30), then deleted.

Batches keep the replies whatever the key's `keep_bodies`: making the output file is the point. Delete the files
when they are read, if the replies shouldn't stay on the hub.

## Not yet

- **Vendors' own batch APIs.** Anthropic's Message Batches and Gemini's batch mode cost half as much. For now a
  batch's requests to a vendor go to its normal API, one by one, at the normal price.
- **The other kinds of files.** OpenAI's `purpose` values other than `batch` aren't taken.
