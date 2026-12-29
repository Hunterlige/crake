# Security

Crake is early software, and nobody outside the project has audited it. This page says whom it trusts, what it defends against and what it leaves to you.

## Reporting a problem

Report it privately to <denis.lusson@gmail.com>, not in a public issue.

Please include the version (`crake --version`), what an attacker can do, and the smallest request or program that shows it. Only the latest version gets fixes.

## Whom the server trusts

**Everyone who can reach it.** The server has no accounts, keys or encryption. It listens on 127.0.0.1 unless told otherwise. Before anyone else may use it, put a gateway in front that does what [the deployment guide](docs/deployment.md#gateway) lists.

## What the server defends against

| Attack | Defense |
| --- | --- |
| A web page in a browser on the same machine | Requests from another `Origin`, or for a `Host` that is not a local name, get a 403. On an address that is not local, name the hosts with `--allowed-host`. |
| One tenant reading another's data | With `--namespace-header`, sessions and reused fits belong to one namespace. Another namespace gets the answer it would get for a session that never existed. Session ids are 192 random bits. |
| Headers without an end | A request whose headers pass 64 KiB gets a 400, and its connection is closed. |
| Malformed bodies | JSON is checked field by field. Arrow is validated before it is read; compressed, delta-encoded and nested columns are refused. |
| Small requests that need much memory | Limits on the body, on the decoded table, on JSON values and on the answer. |
| Many requests that are each within the limits | An estimate of what all requests need together may not exceed `--max-request-bytes` (2 GiB). Beyond it they get a 503. |
| Sending a body or reading an answer slowly | Both must average 100 KB/s after the first 30 seconds. |
| Error messages that leak | Unexpected errors answer with a fixed text. The details go to the server's log only. |

## What it does not defend against

- **Memory is estimated, not enforced.** Run the server with a memory limit of the operating system or container. A context that would be too large to keep is refused before its fit for Kumo-Tabular, TabICL, TabDPT and TabPFN, and only afterwards for the other models. What a fit needs while it runs is not limited, so one within the model's limits can still ask for more than the machine has.
- **Compute is shared.** Fits take turns between namespaces, but one that has started runs to its end. A tenant can slow the others, or use up the memory for requests and contexts so that they get a 503. There are no quotas per tenant.
- **Load is visible.** From its own waiting times and 503s, a tenant can tell that others are busy, though not with what.
- **Connections.** Any number may be open, and one that never completes its headers is not closed.
- **A missing namespace header.** Such requests share one namespace. A session in it is open to anyone who knows its id and also sends no header.
- **The log** can hold parts of a caller's data, in the traceback of an unexpected error. It has no line per request, so log those at the gateway if you need them.

## The client

- The API key is sent as a bearer token to `base_url`, through the proxy if `HTTP_PROXY` or its like names one. Redirects are not followed. Use `https` for any address that is not local, since the client sends the key over plain `http` too.
- `$CRAKE_API_KEY` goes to whatever address a client has, also one that was loaded from a file.
- Key and address are checked before use. A `base_url` with a password in it is refused, since addresses are printed and pickled.
- A server can't send the client to other paths, make it unpack compressed data, or give answers that don't match the rows. It does see your data and choose the predictions, so use one you trust.

## Files

- **Never unpickle an estimator from someone you don't trust.** Unpickling can run any code, as with every scikit-learn model.
- A pickled estimator holds its training rows, though not the API key. Treat the file like the data.
- Model weights come from Hugging Face on first use. Set `HF_HUB_OFFLINE=1` to stop downloads once you have them.
