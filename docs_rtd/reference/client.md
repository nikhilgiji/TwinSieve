# REST Client Reference (`TwinSieveClient`)

`TwinSieveClient` uses only the Python standard library (`urllib.request`) — zero PyTorch, NumPy, or `requests` dependency is required on the client machine.

## Quick Example

```python
from adaptive_selector import TwinSieveClient, TwinSieveAPIError

client = TwinSieveClient(
    base_url="http://127.0.0.1:8080",
    api_key=None,  # or set TWINSIEVE_API_KEY env var
)

try:
    info = client.health()
    sess = client.create_session(name="demo-run", preset="vision_stress", num_samples=2400)
    sid = sess["session_id"]

    batch = client.sample_batch(sid, batch_size=64)
    sim = client.simulate_steps(sid, num_steps=15, batch_size=64)
    audit = client.get_audit_report(sid)
    client.delete_session(sid)
except TwinSieveAPIError as err:
    print(f"API error {err.status_code}: {err.message}")
```

---

## `TwinSieveClient`

::: adaptive_selector.client.TwinSieveClient

---

## `TwinSieveAPIError`

::: adaptive_selector.client.TwinSieveAPIError
