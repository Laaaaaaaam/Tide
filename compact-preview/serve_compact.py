"""Standalone Compact preview: prepare official model inputs and run a localhost server."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile

SETUP = "d89b9c8b53f10b219df918d2fe543f247e1fa2dca939e67016d77bc1bcb6aa05"
SERVER = "7891dddebf601bf0482287cc45eff7082e37ef1cb1a15c40a8c097e27857ed4b"
ASSETS = {
    "Qwen4-35B-A3B-Compact-v3.strata": (15262613504, "8719b8a8062958b26345759020c6f72317ef1a1acd83df2387ca032cf226cbf7"),
    "Qwen4-35B-A3B-PLE-Q4.gguf": (11520226288, "2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60"),
    "tokenizer/tokenizer.json": (13305274, "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"),
    "tokenizer/tokenizer_config.json": (8645, "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"),
    "tokenizer/chat_template.jinja": (11897, "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0"),
    "tokenizer/generation_config.json": (201, "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"),
}

def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()

def prepare(a, setup):
    from strata_control import qwen4_family
    spec = importlib.util.spec_from_file_location("pinned_strata_setup", setup)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    def zstd():
        import zstandard
        return zstandard
    mod.qwen4_ensure_zstd = zstd
    files = {}
    for name, (size, sha) in ASSETS.items():
        p = a.weights / name
        print("Verifying", name, flush=True)
        if p.stat().st_size != size or digest(p) != sha:
            raise ValueError("Weight asset does not match pinned publisher bytes: " + name)
        files[name] = p
    a.prepared.mkdir(parents=True, exist_ok=True)
    local = qwen4_family.main_paths(a.prepared, "Compact")
    main, ple = [files[k] for k in list(ASSETS)[:2]]
    tok = {Path(k).name: p for k, p in files.items() if k.startswith("tokenizer/")}
    result = mod.qwen4_main_prepare(local, main, ple, tok, build="Compact",
                                    free_bytes=shutil.disk_usage(a.prepared).free)
    if not result.get("ok"):
        raise RuntimeError("Strata Control could not prepare these Compact files")
    return local, ple

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--control", required=True, type=Path, help="Official unpacked Strata Control 0.1.79")
    ap.add_argument("--weights", required=True, type=Path, help="The six verified Compact v3 assets")
    ap.add_argument("--prepared", required=True, type=Path, help="Separate directory for generated views")
    ap.add_argument("--engine", type=Path, default=Path(__file__).resolve().parent / "out/win64/strata.exe")
    ap.add_argument("--cuda-bin", type=Path, required=True, help="Directory containing CUDA 13 cuBLAS DLLs")
    ap.add_argument("--port", type=int, default=48746)
    ap.add_argument("--context", type=int, default=32768)
    a = ap.parse_args()
    if not 1024 <= a.port <= 65535 or not 512 <= a.context <= 262144:
        ap.error("port or context is out of range")
    for key in ("control", "weights", "prepared", "engine", "cuda_bin"):
        setattr(a, key, getattr(a, key).resolve())
    if a.prepared.is_relative_to(a.weights) or a.weights.is_relative_to(a.prepared):
        ap.error("weights and generated files must be in separate directories")
    for dll in ("cublas64_13.dll", "cublasLt64_13.dll"):
        if not (a.cuda_bin / dll).is_file():
            ap.error("missing required CUDA DLL: " + dll)
    if not a.engine.is_file():
        ap.error("build Compact Preview or pass your locally built strata.exe")
    setup = a.control / "setup.py"
    if digest(setup) != SETUP or digest(a.control / "serve/server.py") != SERVER:
        raise ValueError("Use the pinned official Strata Control archive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TIDE_AVX2="1", TIDE_HARBOR_MIB="0")
    sys.path.insert(0, str(a.control))
    files, ple = prepare(a, setup)
    from serve import server
    trunk, pack, profile = (files[k].resolve(strict=True) for k in ("gguf", "pack", "profile"))
    key = os.environ.get("STRATA_API_KEY") or secrets.token_urlsafe(32)
    if not os.environ.get("STRATA_API_KEY"):
        print("Local session key; do not share:", key, flush=True)
    os.environ["STRATA_API_KEY"] = key
    with tempfile.TemporaryDirectory(prefix="tide-compact-") as work:
        conf = Path(work) / "local.json"
        cfg = dict(exe=str(a.engine), cwd=work, tokenizer=str(pack / "tokenizer"), model_name="tide-compact",
            port=a.port, arch="qwen4exp_q4_lite", lib_dirs=[str(a.cuda_bin)], drafting="off", effort="off",
            thinking="off", mtp=False, qwen4_mtp_mode="off", env={"TIDE_AVX2":"1","TIDE_HARBOR_MIB":"0"},
            args=["--pack",str(pack),"--native",str(trunk),"--native-dense-gguf",str(trunk),"--ple-gguf",str(ple),
                  "--expert-profile",str(profile),"--expert-cache","auto","--prefill","1024","--max-context",str(a.context),
                  "--kv","int8","--kv-grow","--vram-reserve-mib","2560","--mmap-experts","--ple-io","direct","--spec","2"])
        conf.write_text(json.dumps(cfg), encoding="utf-8")
        return server.main(["--engine","strata","--config",str(conf),"--host","127.0.0.1","--port",str(a.port),
                            "--offline","--max-queue","3","--shutdown-timeout","5"])

if __name__ == "__main__":
    raise SystemExit(main())
