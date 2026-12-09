"""Worker kurulumu ve checkpoint yükleme sözleşmesi (K-057)."""
import hashlib
import json

from ddt.net.serialize import encode_params


def setup_digest(setup):
    payload = json.dumps(setup, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_worker_weights(client, url, setup, params, momentum=None, *, resume=False):
    body, headers = encode_params(params, momentum)
    if resume:
        response = client.post(
            url + "/weights", content=body,
            headers={**headers, "If-Match": f'"{setup_digest(setup)}"'},
        )
        if response.status_code not in (409, 412):
            response.raise_for_status()
            return

    client.post(url + "/setup", json=setup).raise_for_status()
    client.post(url + "/weights", content=body, headers=headers).raise_for_status()
