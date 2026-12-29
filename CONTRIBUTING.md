# Contributing to InstantMAP

Start with a small reproducible example. For a tracking failure, include image count, resolution, capture order, GPU, driver, CUDA version and the command that produced the result. Use a public dataset or synthetic input. For security issues, follow [SECURITY.md](SECURITY.md).

## Choose a module

| Change | Entry points |
| --- | --- |
| Global or incremental SfM | [Offline](instantmap/sfm/offline/), [online](instantmap/sfm/online/), [native solvers](runtime/fast/) |
| Image handoff or Gaussian training | [InstantGS](instantmap/instantgs/), [InstantPGSR](instantmap/instantpgsr/) |
| Monocular depth | [ZipDepth](instantmap/zipdepth/) |
| Storage, jobs, SSH or phone sessions | [System](instantmap/system/) |
| Workbench, mobile capture or camera controls | [Frontend](frontend/) |

Keep the SfM import path independent of the web server and Gaussian trainers. Put local data and intermediate output under `workspace/`. Update both READMEs when changing a public command or a visible workflow.

## Check a change without a GPU

From the project root, check the CLI and JavaScript modules with Python 3.11 and Node.js 22.

```bash
python3 -m compileall -q instantmap runtime scripts
bin/instantmap --help
for file in frontend/*.js; do node --input-type=module --check < "$file"; done
```

For a native change, build on a Linux GPU host following the [quick start](docs/QUICKSTART.md). Run the matching installer command with `--check` and test the affected workflow on public images. Use a separate port and a new state directory for capture tests.

## Benchmarks and releases

Report the exact input split, warm-up policy and measured stages for timing changes. Include registration and pose quality alongside runtime. The [evaluation notes](docs/RESULTS.md) describe the scoring protocol.

```bash
python scripts/plot_sfm.py
python scripts/plot_showcase.py
python scripts/release.py --bundle
(cd dist && sha256sum -c SHA256SUMS)
```

On macOS use `shasum -a 256 -c SHA256SUMS` in `dist/`. The release script creates a full ZIP, independent SfM and ZipDepth ZIPs, and an optional single-commit Git bundle. It does not modify the checkout's Git index or upload files. Set `SOURCE_DATE_EPOCH` to a Unix timestamp to fix archive and commit times. Review archive contents before sharing, then test a fresh clone with `git clone dist/InstantMAP.bundle /tmp/instantmap-check` using an unused destination.

When adding a dependency, include its source, version and license in [the third-party notices](THIRD_PARTY_NOTICES.md). Contributions to InstantMAP's original code are covered by the [Apache License 2.0](LICENSE).
