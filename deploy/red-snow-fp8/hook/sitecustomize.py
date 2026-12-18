import os

try:
    from red_snow_loader import install as install_model_loader

    if os.environ.get("RED_SNOW_SGLANG_PATCHES_BAKED") != "1":
        from patch_sglang import install as install_sglang_patch

        install_sglang_patch()
    install_model_loader()
except Exception as exc:
    # Python's site initialization logs ordinary exceptions and continues.
    raise SystemExit(f"RED-SNOW initialization failed: {exc}") from exc

RED_SNOW_READY = True
