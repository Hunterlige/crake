#!/bin/sh
# Fit a table once over HTTP, ask about new rows, then release it. Needs curl 7.82 or later.
#
# Start a server first:
#     uv run --no-sync python -m crake.server --model kumo-tabular-small
set -eu
url=${CRAKE_BASE_URL:-http://127.0.0.1:8000}

session=$(curl --silent --show-error --fail-with-body "$url/v1/sessions" --json '{
  "model": "kumo-tabular-small",
  "task": {"kind": "classification", "target": {"column_name": "churned"}},
  "schema": {"instance_table": {"columns": {
    "age": {"dtype": "int64"}, "plan": {"dtype": "string"}, "churned": {"dtype": "string"}
  }}},
  "context": {"instance_table": {
    "format": "arrays",
    "columns": ["age", "plan", "churned"],
    "rows": [
      [25, "free", "yes"], [47, "pro", "no"], [22, null, "yes"],
      [51, "pro", "no"], [31, "free", "yes"], [38, "pro", "no"]
    ]
  }}
}')
echo "$session"
id=$(echo "$session" | sed 's/.*"session_id": *"\([^"]*\)".*/\1/')

# Repeat this for as many queries as you like: only the new rows are sent.
curl --silent --show-error --fail-with-body "$url/v1/sessions/$id/predictions" --json '{
  "predict": {"instance_table": {
    "format": "arrays",
    "columns": ["age", "plan"],
    "rows": [[29, "free"], [44, "pro"]]
  }},
  "output": {"fields": ["prediction", "probabilities"]}
}'
echo

curl --silent --show-error --fail-with-body --request DELETE "$url/v1/sessions/$id"
