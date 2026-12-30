# Deployment

Crake is one process that holds weights and fitted contexts in memory. It has no authentication, so put a [gateway](#gateway) in front of it. [API.md](../API.md) describes the endpoints, and [how the engine works](how-it-works.md) explains the terms used here.

## One server

```bash
crake serve kumo-tabular-small --threads 4 --max-context-bytes 8589934592
```

It listens only once its models are loaded, so a server that answers `GET /v1/health/ready` is ready. The answer turns to 503 if the engine stops; then restart the process.

**Weights** come from Hugging Face on the first start and are cached in `~/.cache/huggingface`, or under `HF_HOME`. Keep that directory between restarts. To fetch them ahead of time, for an image or a machine without a network, run `crake download` with the same models, and the same `--task` if you use it. It loads nothing into memory, and prints the files. With `HF_HUB_OFFLINE=1` the server uses the cache and does not contact Hugging Face.

**Without your own server:** a Python program can run the engine itself, as [`examples/survival.py`](../examples/survival.py) does.

## Sessions

`POST /v1/sessions` fits a table and returns a `session_id`. Later requests send only new rows. Use sessions when you ask about one table more than once.

- A session expires after an hour without requests, and is lost when its process stops. Requests for it then get a 404 with the code `SESSION_NOT_FOUND`. Fit again; keep the labeled rows for this.
- Delete sessions you no longer need. They hold their memory until then.
- `CrakeClassifier` and `CrakeRegressor` do both for you.

`POST /v1/predictions` sends the table with every request. It is simpler, but slower for repeated questions, and it reuses fits only if you configure tenants (below).

## Memory

Plan for four parts:

- the weights. Kumo-Tabular has a network for each task; with `--task classification` or `--task regression` the server loads only one, and refuses the other task;
- `--max-context-bytes` (4 GiB) for fitted contexts;
- `--max-request-bytes` (2 GiB) for the bodies and answers of all requests together. This is an estimate, not a hard limit;
- what a fit or a large predict needs while it runs. Nothing limits this, so test with your largest table and set a memory limit on the process or container.

With 1,000 rows, 10 numerical features and each model's default estimators, one fitted context takes 1,064 MiB for TabDPT, which has 8, and 51 to 59 MiB for Kumo-Tabular small and large, TabICL, SurvivalPFN and CausalPFN, which have 1. For your own, fit it without the engine (`spec` is a `ContextSpec`, see [API.md](../API.md#engine-api)):

```python
from crake import models

fitted = models.load("kumo-tabular-small").fit(spec, lambda: None)
print(f"{fitted.nbytes / 2**20:.0f} MiB")
```

When sessions fill the first budget, or requests the second, the server answers 503 with the code `OVERLOADED`. Delete sessions, raise the budget or add a replica.

## Threads

The engine runs one model call at a time, and `--threads` sets how many cores that call uses. More threads help fits, large predicts and many estimators. A single row uses only as many as help it: at most 2 on Apple silicon, whose cores share their matrix units, and at most 8 on x86. Measure with your own tables; `metadata.timing_seconds` in each answer splits the time into `queued`, `fit` and `predict`.

- If `predict` is the larger part, try another thread count or a smaller model.
- If `queued` is, the process is busy: add replicas.

With several processes on one machine, set `--threads` so that they do not add up to more than its cores. By default each uses as many as PyTorch picks for the whole machine.

## Gateway

The gateway must do these things:

1. **Authenticate, and end TLS.** Anyone who reaches Crake can use it, so nothing but the gateway may.
2. **Name the tenant.** Start Crake with `--namespace-header X-Org`, and have the gateway set that header itself, on every request, replacing whatever the caller sent. Crake trusts it, and requests without it share one namespace. Tenants cannot use each other's sessions, and repeated one-shot requests reuse their fit.
3. **Send a `Host` that Crake accepts.** While it listens on a local address, it refuses other names unless you list them with `--allowed-host`. On other addresses it accepts every `Host`, until you use `--allowed-host`. After that, health checks must send an allowed name too.
4. **Limit callers.** Crake has no quotas. Limit each caller's requests, connections and sessions, and close idle connections.
5. **Allow large bodies and slow answers.** Crake takes bodies of up to 128 MiB, and a fit can take minutes. The Python client waits 10 minutes.
6. **Remove `Origin`** if web pages call it from another address.

Crake speaks plain HTTP. Keep the network between the two private.

## Several replicas

Each session lives in one process, and replicas share nothing. So every request for a session must reach the replica that created it. The session id is not enough to route by: the server picks it, after the gateway has already chosen a replica.

**Route by tenant.** Hash the header that names the tenant. Then its sessions, and the one-shot fits it can reuse, are all in one place. This is an nginx gateway for two replicas, without the limits of step 4:

```nginx
# Replace the key. "~^...$" compares it exactly, including case.
map $http_authorization $org {
    default "";
    "~^Bearer replace-with-a-long-random-key$" acme;
}

upstream crake {
    hash $org consistent;
    server 10.0.0.1:8000;
    server 10.0.0.2:8000;
}

server {
    listen 443 ssl;
    ssl_certificate /etc/nginx/tls/cert.pem;
    ssl_certificate_key /etc/nginx/tls/key.pem;

    client_max_body_size 128m;
    proxy_read_timeout 600s;

    location /v1/ {
        if ($org = "") {
            return 401;
        }
        proxy_set_header X-Org $org;
        proxy_set_header Origin "";
        proxy_pass http://crake;
    }
}
```

Each replica then runs with

```bash
crake serve kumo-tabular-small --host 0.0.0.0 --namespace-header X-Org --allowed-host crake
```

where `crake` is the name of the `upstream` block, which nginx sends as `Host`. The Python client sends its key as `Authorization: Bearer ...`: set `CRAKE_BASE_URL` and `CRAKE_API_KEY`.

**One tenant larger than one replica** needs its sessions spread out. A gateway can do that with a cookie that names the replica. `CrakeClient` keeps cookies, so everything one client object fits stays reachable through it. Other clients need to send the cookie themselves.

**When replicas change,** the sessions of those that stopped are gone, and tenants may move to another replica. Their next request gets a 404, and the scikit-learn estimators then fit again on their own. Expect a burst of fits after a deployment.
