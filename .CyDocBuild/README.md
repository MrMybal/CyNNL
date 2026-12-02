# Documentation toolchain

This workspace uses the official local CyDoc **0.2.0** package, packed from the [CyDoc repository](https://github.com/MrMybal/CyDoc). It is included under `vendor/` so a registry package with the same name is never substituted. Node.js 22 or newer is required only to generate the manual.

From this directory:

```sh
npm ci
npm run build
npm run check
```

Both CyDoc commands write `../Documentation/`. Edit `manual/en/` first and update the complete `manual/fr/` translation with matching page IDs, anchors and revisions. The public reader is `Documentation/Documentation.html`; distribute its entire directory. Keep generation notes and verification artifacts in ignored `internal/`, outside the human manual. Do not edit generated bundles or manifests.

The library build does not use Node.js or CyDoc. This workspace is for contributors; it is not part of the manual runtime.
