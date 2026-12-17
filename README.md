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

`.github/workflows/release.yml` runs on a tag `vX.Y.Z` (the upstream sglang
version): release-mode build, the smoke test on a clean Linux runner, then
TestPyPI, PyPI (Trusted Publishing, behind the `pypi` environment's required
reviewer) and a GitHub release carrying the wheel, its SBOM and the build
records. No PyPI token is stored anywhere.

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
