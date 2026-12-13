"""Exercise a live K3.1 recipe. Only sends fixed prompts, no client tool is executed."""

import argparse
import base64
import io
import json
import time
import urllib.request
from pathlib import Path


def smoke(url, key, cases):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(path, **data):
        req = urllib.request.Request(
            url.rstrip("/") + "/v1/" + path,
            json.dumps(
                {"model": "kimi-k3.1-pro", "temperature": 0, **data}, ensure_ascii=False
            ).encode(),
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                "anthropic-version": "2023-06-01",
            },
        )
        start = time.monotonic()
        with opener.open(req, timeout=600) as res:
            if data.get("stream"):
                stream = []
                for row in res:
                    if row.startswith(b"data: ") and row.strip() != b"data: [DONE]":
                        stream.append(json.loads(row[6:]))
                value = stream
            else:
                value = json.load(res)
        print(path, f"{time.monotonic() - start:.2f}s", flush=True)
        return value

    def messages(content):
        return [{"role": "user", "content": content}]

    if "text" in cases:
        msg = messages("What is the capital of France? Answer in one word.")
        count = post("messages/count_tokens", messages=msg)["input_tokens"]
        replies = []
        for spec in (False, False, True):
            res = post(
                "chat/completions", messages=msg, max_tokens=18, speculative=spec
            )
            answer = res["choices"][0]
            usage = res["usage"]
            print("speculation", spec, answer, usage, flush=True)
            assert usage["prompt_tokens"] == count
            replies.append(answer)
        assert replies[0] == replies[1] == replies[2]
        assert "paris" in answer["message"]["content"].lower()
        assert usage["prompt_tokens_details"]["cached_tokens"] == count - 1
        events = post("messages", messages=msg, max_tokens=18, stream=True)
        assert events[-1]["type"] == "message_stop"
        text = "".join(e.get("delta", {}).get("text", "") for e in events)
        print("Anthropic", text)
        assert text == answer["message"]["content"]

    if "image" in cases:
        from PIL import Image

        for color in ("red", "blue"):
            buf = io.BytesIO()
            Image.new("RGB", (56, 56), color).save(buf, format="PNG")
            query = messages(
                [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": base64.b64encode(buf.getvalue()).decode(),
                        },
                    },
                    {
                        "type": "text",
                        "text": "What color is the image? One English word.",
                    },
                ]
            )
            response = post("messages", messages=query, max_tokens=20)
            print("image", color, response["content"], response["usage"], flush=True)
            assert (
                color in "".join(b.get("text", "") for b in response["content"]).lower()
            )

    if "tool" in cases:
        fn = {
            "name": "add",
            "description": "Sum two integers.",
            "input_schema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }
        query = messages("Use add with a=2 and b=3.")
        response = post(
            "messages",
            tools=[fn],
            tool_choice={"type": "any"},
            messages=query,
            max_tokens=120,
        )
        print("tool", response["content"], response["stop_reason"], flush=True)
        tool = next(b for b in response["content"] if b["type"] == "tool_use")
        assert response["stop_reason"] == "tool_use" and tool["name"] == "add"
        assert tool["input"] == {"a": 2, "b": 3}
        dialogue = [
            *query,
            {"role": "assistant", "content": response["content"]},
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool["id"], "content": "5"}
                ],
            },
        ]
        response = post("messages", tools=[fn], messages=dialogue, max_tokens=38)
        print("result", response["content"], response["usage"], flush=True)
        assert any("5" in b.get("text", "") for b in response["content"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", required=True, help="Gateway origin without /v1")
    cli.add_argument("--key-file", type=Path, required=True)
    cli.add_argument(
        "--cases",
        nargs="+",
        choices=("text", "image", "tool"),
        default=["text", "image", "tool"],
    )
    args = cli.parse_args()
    smoke(args.url, args.key_file.read_text().strip(), args.cases)
