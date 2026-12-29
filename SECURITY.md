# Running InstantMAP safely

InstantMAP is a single-operator workstation application. Run the GPU process as an unprivileged user. Use a dedicated account on a shared GPU host. Other users with access to a host's loopback interface may be able to reach its local control page.

## Desktop and phone

- Keep the desktop listener on loopback (default port 17501). Use `instantmap connect` over SSH to reach a remote GPU host. Avoid public port forwarding and shared reverse proxies.
- For offline use, start the service with `--no-phone`. For capture, restrict the phone HTTPS port (default 17502) to a trusted LAN. Provide a trusted certificate and key with `--cert` and `--key`. The fallback certificate is temporary and self-signed.
- Treat the QR code, phone URL and browser session as credentials. Share them only with the intended operator. An unused QR code expires in five minutes. An established pairing can continue across capture rounds.
- Limit `--input-root` and `--save-root` to the directories the operator needs. Keep operating system credentials, unrelated datasets and home directories outside those roots.

## Data and extensions

The GPU host keeps captured images, pose logs and offline models under `workspace/state` by default, including sessions with auto-save disabled. Reset clears the active preview. Saved captures and exported models remain on disk. Use a separate `--state` directory when testing on someone else's equipment. Review the saved files before sharing or deleting them.

Use **Home → Storage** to inspect the actual GPU host paths. **Scene history** offers permanent deletion to the desktop operator. Deleting a saved scene includes its bundled images and model. Deleting a phone capture includes its original photos, additional scans, pose logs and reconstruction revisions. Independent exports and external source folders stay in place. Back up data you need before confirming. If a folder contains unrecognized files, inspect it on the host. The workbench leaves that folder in place.

Treat `.env`, `.launch.env`, native extensions and local build scripts as executable code. Use trusted upstream checkouts and weights. Build TensorRT engines on the machine that will run them. Keep raw captures, pairing material, machine settings and generated binaries out of source control.

## Reporting a vulnerability

Use **Security → Report a vulnerability** on the repository if private reporting is enabled. Otherwise, ask the maintainers for a private contact in a public issue without disclosing technical details. In private, include the affected version, operating system and a minimal reproduction with synthetic data. Omit access tokens, private URLs, SSH configuration, personal photos and pairing codes.
