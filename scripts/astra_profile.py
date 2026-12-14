"""Opt-in Responses SSE input-token profile; not proof of model identity."""

import argparse
import http.client
import json
import os
import sys
from urllib.parse import urlsplit


KINDS = ("plain", "tool", "extra")
REFERENCES = {"6.3": (36, 71, 88), "6.2": (36, 81, 108)}


def sample(model, kind):
    if kind not in KINDS:
        raise ValueError("Unknown sample")
    body = dict(
        model=model, stream=True, store=False,
        instructions="If echo is available call it with the answer as nonce, otherwise reply only with the answer.",
        input=[dict(role="user", content=[
            dict(type="input_text", text="Return exactly 123456789012")
        ])],
        reasoning=dict(effort="low"),
    )
    if kind in ("tool", "extra"):
        tool = dict(
            type="function", name="echo", strict=True,
            description="Echo the supplied nonce unchanged.",
            parameters=dict(
                type="object", properties={"nonce": dict(type="string")},
                required=["nonce"], additionalProperties=False,
            ),
        )
        body.update(tools=[tool], tool_choice=dict(type="function", name="echo"))
        if kind == "extra":
            body["tools"].append(dict(tool, name="unused", description="Do not use."))
    return body


def input_tokens(lines):
    data = []
    for raw in lines:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        if line or not data:
            continue
        payload = "\n".join(data)
        data.clear()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        if not isinstance(event, dict):
            raise ValueError("Invalid SSE event")
        kind = event.get("type")
        if kind in ("error", "response.failed", "response.incomplete"):
            raise ValueError("Unsuccessful Responses event")
        if kind == "response.completed":
            response = event.get("response")
            if not isinstance(response, dict) or response.get("status") != "completed":
                raise ValueError("Invalid completed response")
            usage = response.get("usage")
            count = usage.get("input_tokens") if isinstance(usage, dict) else None
            if type(count) is not int or count <= 0:
                raise ValueError("Missing or invalid input_tokens")
            return count
    raise ValueError("No completed response")


def request(endpoint, key, body):
    conn = http.client.HTTPSConnection(endpoint.hostname, endpoint.port, timeout=60)
    try:
        conn.request("POST", endpoint.path.rstrip("/") + "/responses",
                     body=json.dumps(body).encode("utf-8"),
                     headers={"Authorization": "Bearer " + key,
                              "Content-Type": "application/json",
                              "Accept": "text/event-stream"})
        with conn.getresponse() as response:
            if response.status != 200 or response.headers.get_content_type() != "text/event-stream":
                raise ValueError("Expected HTTP 200 SSE")
            return input_tokens(response)
    finally:
        conn.close()


def deltas(counts):
    plain, tool, extra = counts
    return tool - plain, extra - tool


def classify(counts):
    for version, reference in REFERENCES.items():
        if deltas(counts) == deltas(reference):
            return version, counts[0] - reference[0]
    return None, None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", action="store_true",
                        help="Send three potentially billable requests")
    parser.add_argument("--base-url", help="HTTPS API base URL including /v1")
    parser.add_argument("--model", help="Exact model ID to request")
    parser.add_argument("--expect", choices=REFERENCES, default="6.3")
    args = parser.parse_args(argv)
    if not args.run:
        parser.print_help()
        return 0
    if not args.base_url or not args.model:
        parser.error("--run requires --base-url and --model")
    try:
        endpoint = urlsplit(args.base_url)
        valid = (endpoint.scheme == "https" and endpoint.hostname
                 and endpoint.username is None and not endpoint.query
                 and not endpoint.fragment and endpoint.port != 0)
    except ValueError:
        valid = False
    if not valid:
        parser.error("Use an HTTPS base URL without credentials, query or fragment")
    key = os.environ.get("MODELTRUTH_API_KEY")
    if not key:
        parser.error("Set MODELTRUTH_API_KEY")
    try:
        counts = tuple(request(endpoint, key, sample(args.model, k)) for k in KINDS)
    except (OSError, ValueError, http.client.HTTPException):
        print("Profile unavailable: HTTP, SSE or usage error.", file=sys.stderr)
        return 2
    version, offset = classify(counts)
    print("input_tokens (plain, tool, extra):", counts)
    print("deltas (tool-plain, extra-tool):", deltas(counts))
    print("Expected:", args.expect, REFERENCES[args.expect],
          "deltas:", deltas(REFERENCES[args.expect]))
    print("Profile:", version or "unknown", "— not proof of model identity.")
    if offset:
        print(f"WARNING: common input-token offset {offset:+d}; "
              "check prompt injection or serialization changes.", file=sys.stderr)
    if version != args.expect:
        print("WARNING: deltas differ from the expected profile.", file=sys.stderr)
    return int(version != args.expect or bool(offset))


if __name__ == "__main__":
    sys.exit(main())
