# The unified API contribution layer

- **Date:** 2026-11-19
- **Type:** feature
- **Scope:** `core`, `server`, `docs`

[中文版](2026-11-19-unified-api-contributions.zh.md)

Modules and plugins can contribute endpoints to one unified API layer. An endpoint is one contribution in the contributor's manifest — the same `contributes` entry plus a `@Bind` code half every other slot takes — and each of its two faces carries a bind declaration typed `boolean | options`: `true` binds the face at its default shape, `false` leaves it unbound, an options object binds it at the declared shape (a CLI command key with summaries, or an HTTP path, method and summaries). The contract types ship from `@prismshadow/penguin-core/plugin`.

The layer serves the endpoints it holds through one route group, `/api/apis`: a listing open to any signed-in user, and two admin-only invoking surfaces — `invoke` calls an endpoint's HTTP face, `run` executes its CLI face and answers exit code and output. Authorization is the layer's own cross-cutting: nothing it serves is public, and no existing route group's gate is widened. Per-endpoint auth customization is left as a separate decision.

`UnifiedApiModule` joins the platform tree beside the plugin CLI command provider; the existing plugin CLI command surface and the HTTP route-group gates are unchanged.
