# Tide

Personal mirror maintained by [Laaaaaaaam](https://github.com/Laaaaaaaam).
The [original Lam-Arc project](https://github.com/Lam-Arc/Tide) and its
[original releases](https://github.com/Lam-Arc/Tide/releases) remain available.
The mirrored release tags and source archives retain the original contents and attribution.

Two separate Windows-first local inference projects. They do not share a model format or a release version.

| Project | Runtime | Model format |
| :-- | :-- | :-- |
| [**Tide Core 0.2.11**](core/README.md) | Independent C++/CUDA engine and Python CLI / localhost API | Qwen4-35B-A3B UD-IQ4_XS with the specified PLE asset |
| [**Tide Compact Preview 0.1.7**](compact-preview/README.md) | **Strata-derived** native engine, built as `strata.exe` | Qwen4-35B-A3B Compact v3 and PLE, prepared with official Strata Control |

[Core release](https://github.com/Laaaaaaaam/Tide/releases/tag/core-v0.2.11) · [Compact Preview release](https://github.com/Laaaaaaaam/Tide/releases/tag/compact-preview-v0.1.7)

The release archives contain source and build instructions, not installers, model weights, model-derived caches or vendor binaries. Neither engine requires Sunday. Start with the README for your model format; **Core cannot read Compact**. These are preview runtimes, not a general-purpose model compatibility claim.

See [LICENSING.md](LICENSING.md) for the separate licensing boundaries.
