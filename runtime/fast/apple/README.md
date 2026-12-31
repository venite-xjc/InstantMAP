# Apple Silicon

Run InstantMAP locally with Metal on an Apple Silicon Mac. Use native arm64
Python 3.12, Xcode Command Line Tools and Eigen 3.4. The commands below assume
Eigen is installed at `/opt/homebrew/include/eigen3`. For another location,
set `EIGEN` to the directory containing `Eigen/Dense`.

Run these commands from the repository root.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
bin/instantmap doctor
```

Double-click **Start InstantMAP.command** or use the usual
[`bin/instantmap` commands](../../../README.md#command-line). The first local
run builds the native libraries. An explicit `IMAP_SSH` setting or
`bin/instantmap connect` still selects a remote host.

For [phone capture](../../../README.md#live-capture), use a trusted private
network. If automatic detection cannot select a private address, the desktop
still opens. Use `--phone-interface` or `--phone-ip` to select a trusted
interface explicitly. Use InstantGS for post-capture refinement. InstantPGSR
is available for offline jobs. Optional ZipDepth needs the
[model assets](../../../docs/ZIPDEPTH.md) and a Metal-enabled PyTorch build.

## Development

`launch.py` creates a private copy of the Python entry points in
`.build/apple/` and applies `bindings.patch` there. The CLI and its workers
share that copy. The frontend, Metal sources and default workspace stay in
the checkout. If upstream interfaces change, review the bindings and run
`.venv/bin/python runtime/fast/apple/check.py` to rebuild and test the module.
