"""OFFLINE ONLY: original AutoTokenizer expected values, never Mirage outputs."""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import tempfile
from pathlib import Path

from build_assets import (
    MODEL_ID,
    REVISION,
    SOURCE_PINS,
    _publish_file,
    metadata_for,
    read_sources,
)

REFERENCE_IMAGE = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
SAMPLES = (
    ("empty", ""),
    ("ascii", "Hello, world!"),
    ("chinese", "你好，世界！请用中文回答。"),
    ("unicode", "café cafe\u0301 Ελληνικά العربية 日本語 한국어"),
    ("emoji", "😀👩\u200d💻🏳️\u200d🌈"),
    ("whitespace", " \t\n\r\n  a\u00a0b\u3000c  "),
    ("code", "def f(x):\n    return x + 123456789\n"),
    ("embedded_nul", "A\u0000B"),
    ("non_special_added", "<think>分析</think><tool_call>x</tool_call>/nothink"),
    ("special_adjacent", "<|endoftext|>[gMASK]<sop><|user|>你好<|assistant|>"),
    ("eos_adjacent", "<|endoftext|><|user|><|observation|>"),
)


def _provider_sources(
    frontend, auto_tokenizer, transformers, tokenizers
) -> dict[str, str]:
    import tokenizers.tokenizers as native

    paths = {
        Path(__file__).resolve(),
        Path(__file__).with_name("build_assets.py").resolve(),
        Path(transformers.__file__),
        Path(tokenizers.__file__),
        Path(native.__file__),
    }
    for item in (
        auto_tokenizer,
        type(frontend),
        frontend.encode,
        frontend.decode,
        frontend.convert_tokens_to_ids,
    ):
        path = inspect.getsourcefile(item)
        if path is None:
            raise ValueError("cannot identify actual official Python provider source")
        paths.add(Path(path))
    return {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def capture(source_dir: Path, output: Path) -> dict:
    sources = read_sources(source_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("Oracle output already exists; preserve previous evidence")
    # These settings affect only this OFFLINE process. No model is constructed.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import tokenizers
    import transformers
    from transformers import AutoTokenizer

    metadata = metadata_for(sources)
    with tempfile.TemporaryDirectory(
        prefix="mirage-official-text-reference-"
    ) as temporary:
        frozen = Path(temporary)
        for name, raw in sources.items():
            (frozen / name).write_bytes(raw)
        read_sources(frozen)
        frontend = AutoTokenizer.from_pretrained(
            str(frozen), local_files_only=True, trust_remote_code=False
        )
        if type(frontend).__name__ != "TokenizersBackend":
            raise ValueError(
                f"expected original TokenizersBackend, got {type(frontend).__name__}"
            )
        if len(frontend.get_vocab()) != metadata["tokenizer"]["vocab_size"]:
            raise ValueError("official provider vocabulary differs")
        provider_sources = _provider_sources(
            frontend, AutoTokenizer, transformers, tokenizers
        )
        cases = []
        for name, text in SAMPLES:
            encodings = []
            for add_special_tokens in (False, True):
                ids = frontend.encode(text, add_special_tokens=add_special_tokens)
                if any(type(value) is not int or value < 0 for value in ids):
                    raise ValueError("original tokenizer returned malformed token IDs")
                encodings.append(
                    {
                        "add_special_tokens": add_special_tokens,
                        "ids": ids,
                        "decoded_keep_special": frontend.decode(
                            ids,
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        ),
                        "decoded_skip_special": frontend.decode(
                            ids,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        ),
                    }
                )
            cases.append({"name": name, "text": text, "encodings": encodings})
        special_tokens = []
        for row in metadata["special_tokens"]:
            ids = frontend.encode(row["content"], add_special_tokens=False)
            if ids != [row["id"]]:
                raise ValueError(
                    "official special-token mapping differs from tokenizer asset"
                )
            special_tokens.append(
                {**row, "ids": ids, "is_eos": row["id"] in metadata["eos_token_ids"]}
            )
        if read_sources(frozen) != sources or read_sources(source_dir) != sources:
            raise ValueError("official assets changed during capture")
        if provider_sources != _provider_sources(
            frontend, AutoTokenizer, transformers, tokenizers
        ):
            raise ValueError("official provider source changed during capture")
    result = {
        "schema_version": 1,
        "kind": "mirage-official-text-reference",
        "expected_only": True,
        "scope": "raw-text tokenizer only; no model/chats/template/numerical acceptance",
        "source": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "files": {
                name: {"bytes": length, "sha256": sha}
                for name, (length, sha) in SOURCE_PINS.items()
            },
        },
        "provider": {
            "class": type(frontend).__name__,
            "transformers_version": importlib.metadata.version("transformers"),
            "tokenizers_version": importlib.metadata.version("tokenizers"),
            "source_sha256": provider_sources,
            "required_image": REFERENCE_IMAGE,
            "image_identity_requires_external_evidence": True,
        },
        "metadata_sha256": hashlib.sha256(
            (json.dumps(metadata, indent=2, sort_keys=True) + "\n").encode()
        ).hexdigest(),
        "cases": cases,
        "special_tokens": special_tokens,
        "eos_token_ids": metadata["eos_token_ids"],
    }
    raw = (
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    _publish_file(output.parent, output.name, raw)
    return {
        "output": str(output),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "case_count": len(cases),
        "expected_only": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(capture(args.source_dir, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
