# dsmlang

An unofficial, hardened and reduced redistribution of
[SGLang](https://github.com/sgl-project/sglang) that serves one model family,
Qwen4 vision-language (`Qwen/Qwen4-35B-A3B`, `-FP8`), on NVIDIA H100 / H200,
in BF16 and FP8 only.
Not affiliated with, endorsed by, or sponsored by the SGLang project or Qwen.

**Upstream code is never committed here.** A release is a pure function of
*(upstream wheel on PyPI, `overlay/`)*: the Qwen4 backport as a patch series,
then the overlay's anchored edits. The reason for each change is next to it
in the code.

## Layout

| Path | What it does |
|---|---|
| `overlay/fetch_upstream.py` | Downloads upstream's wheel from PyPI, checks its SHA-256 and the 14-day cooldown, unpacks it |
| `overlay/patches/sglang-<version>-qwen4/` | The Qwen4 backport: `git format-patch` series from upstream main, `series`, `SHA256SUMS`, and a README with every conflict resolution |
| `overlay/apply_patches.py` | Applies that series to the unpacked wheel; fails if a patch does not apply or applies to nothing |
| `overlay/removed.py` | The dependencies, directories, Rust extensions, models and processors dsmlang leaves out, with the reason for each |
| `overlay/dsmlang_overlay.py` | Hardening, feature removal and metadata edits applied to the unpacked wheel |
| `overlay/runtime/policy.py` | Installed as `sglang/srt/dsmlang_policy.py`: start-up refusals and the `trust_remote_code` allowlist |
| `overlay/runtime/ipc_unpickler.py` | Installed as `sglang/srt/utils/dsmlang_ipc_unpickler.py`: the restricted unpickler for IPC fields |
| `overlay/metadata.py` | The METADATA rewrite (name, license expression, Requires-Dist, no extras) |
| `overlay/static_check.py`, `overlay/hardening.py` | Re-reads the result without importing it: every module the server loads at start, followed import by import, needs nothing removed; the hardening is still in place |
| `overlay/resolve_requirements.py` | Resolves Requires-Dist for Linux x86_64 / CPython 3.12, with hashes |
| `overlay/audit.py` | OSV audit of the resolved set, upstream `sglang` itself, and the Rust crates in the kept extension (from horo-next) |
| `overlay/sbom.py` | CycloneDX 1.5 SBOM embedded in the wheel (PEP 770): dependencies, the Rust crates, the backport and the overlay as patches against upstream's wheel |
| `overlay/sonatype.py`, `overlay/sonatype_check.py` | Sonatype check of the SBOM (needs `SONATYPE_GUIDE_TOKEN`; from horo-next) |
| `overlay/repack_wheel.py` | Renames the distribution, adds NOTICE, rewrites RECORD, zips a reproducible wheel |
| `overlay/build.sh` | All of the above, in order |
| `overlay/tests/smoke_docker.sh` | Installs the wheel with its pinned dependencies in a clean Linux x86_64 container and runs `smoke_linux.py` (no GPU) |
| `pypi/README.md` | The project description on PyPI |
| `docs/release-checklist.md` | What has to be true before a version is uploaded to PyPI |

## Building

```bash
overlay/build.sh 1.0.0 build/1.0.0
overlay/tests/fetch_remote_code.sh build/qwen4    # reviewed Qwen4 remote code, pinned by revision and SHA-256
overlay/tests/smoke_docker.sh build/1.0.0 build/qwen4/remote-code
```

Requires Python 3.11+, uv, git (for `git apply`) and, for the smoke test,
Docker. Outputs in the work directory: `dist/dsmlang-X.Y.Z-*.whl` (SBOM
inside), `dist/dsmlang-X.Y.Z.cdx.json` (SBOM with the wheel's hash),
`requirements-hashes.txt` (for `pip install --require-hashes`),
`audit-X.Y.Z.json`, `release-notes.md`, `static-check.txt`, `fetch.json`.

`DSMLANG_AUDIT_FAIL=1` is release mode: any advisory (OSV or Sonatype) stops
the build, and so does a missing `SONATYPE_GUIDE_TOKEN`.

## Releasing

`.github/workflows/release.yml` runs on a tag `vX.Y.Z` (built from upstream
sglang X.Y.Z) or `vX.Y.Z.N`, N ≥ 1 (a dsmlang fix on the same upstream
release; `X.Y.Z.0` is refused, PEP 440 makes it equal to `X.Y.Z`): release-mode build, the smoke test on a clean Linux runner, then
TestPyPI, PyPI (Trusted Publishing, behind the `pypi` environment's required
reviewer) and a GitHub release carrying the wheel, its SBOM and the build
records. No PyPI token is stored anywhere.

## GPU validation

The CI smoke test has no GPU. Before a tag, run
`overlay/tests/gpu/run_gpu_validation.sh` on a Hopper machine (H100 / H200,
CUDA 13 driver, glibc ≥ 2.34, ≥ 128 GB RAM; disk ≥ 100 GB for the FP8 runs,
≥ 220 GB with BF16). It needs no credential.

```bash
# on your machine: copy the build output and the scripts
scp -P <port> build/1.0.0/dist/dsmlang-*.whl build/1.0.0/dist/dsmlang-*.whl.sha256 \
    build/1.0.0/requirements-hashes.txt overlay/tests/gpu/* root@<host>:/root/bundle/
# on the GPU machine
bash /root/bundle/run_gpu_validation.sh /root/bundle
# back on your machine
scp -P <port> 'root@<host>:/root/dsmlang-gpu/results-*.tar.gz' .
```

It installs the wheel with the hash-pinned dependencies, downloads
`Qwen/Qwen4-35B-A3B-FP8` (and, with one GPU of ≥ 120 GB or two GPUs,
`Qwen/Qwen4-35B-A3B`) at the reviewed revisions, and for each of `fp8`,
`fp8-mtp`, `bf16`, `bf16-mtp` starts `sglang serve` and runs
`gpu_checks.py`: text, reasoning effort (low / none / invalid), streaming,
images (colour, digits, two images, 2560 px, multi-turn, with thinking), tool
calls (with the tool result, with thinking, streamed, not needed), a repeated
long prompt (prefix cache), 24 concurrent text + image requests and a long
decode. It then scans the server log for IPC allowlist refusals and
flashinfer downloads. `report.md` in the results tarball has the summary.

## Principles

**Upstream's binaries, our Python.** The one compiled extension kept from
upstream's wheel (the radix-tree `mem_cache`) is byte for byte upstream's;
the CUDA kernels come from upstream's separate wheels (`sglang-kernel`,
`flashinfer-python`, ...), installed as dependencies.

**Remove, don't switch off.** Pickle IPC, serialized logit processors, the
Rust and gRPC servers and the audio endpoints are removed; the settings that
would turn them back on stop the server at start with the reason.

**Fail closed.** Every code edit uses an exact anchor and stops the build if
upstream moved it; `static_check.py` then checks the result independently.

## Licensing

SGLang and therefore dsmlang: Apache-2.0 (`LICENSE`). dsmlang's modifications
are listed in `NOTICE` and marked `dsmlang:` in the source. The Rust crates
compiled into the kept extension are listed with their license texts in
`THIRD_PARTY_LICENSES` inside the wheel. This repository's tooling:
Apache-2.0, except `overlay/audit.py`, `overlay/sonatype.py` and
`overlay/sonatype_check.py`, adapted from horo-next under the MIT License
(`LICENSES/MIT-horo-next.txt`).
