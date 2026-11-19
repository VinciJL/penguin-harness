/**
 * The unified API contribution contract: the data halves of one endpoint, and the bind
 * declarations that say which faces it is bound out on.
 *
 * An endpoint is ONE contribution of a `@Component` (or `@Module`) class: the
 * `contributes["UnifiedApiModule.endpoints"]` entry is its data half (its name plus the two
 * bind declarations) and the `@Bind(entry.id)` field is its code half — the same class shape
 * the sandbox backends and the plugin CLI commands are written with. One registration, two
 * faces; the declaration on each face is `boolean | <options>`:
 *
 *   - `true` binds the face out at its default shape — the http face at
 *     `/api/apis/<name>`, the cli face at a command keyed by the endpoint's name,
 *   - `false` leaves the face unbound (the service for it does not exist),
 *   - an options object binds the face out at the declared shape.
 *
 * Authorization is the layer's own cross-cutting, not a per-endpoint field: everything the
 * layer serves is reached through one authenticated route group, and its invoking surfaces
 * are admin-only. Nothing here carries an auth field on purpose — per-endpoint gates are a
 * separate decision.
 *
 * The types a contributor compiles against live beside the CLI command contract so a plugin
 * package needs no runtime dependency on the harness (see plugins/README.md). The data half
 * must stay JSON: the boot checker validates it against the slot's schema.
 */
import type { CliCommandSummary } from "./cli/index.js";
import type { JsonObject } from "./kernel/json.js";

/**
 * The cli bind of one endpoint: the command key (`a.b.c` — the same contract as
 * `CliCommandData.key`, cli/index.ts) and the one-line summaries help prints. Required when
 * `cli` binds with options.
 */
export interface CliBindOptions {
  /** `a.b.c` — the argv segments the bound command answers. */
  key: string;
  /** The one-line summary help prints, per language. */
  summary: CliCommandSummary;
}

/** The HTTP methods an endpoint's http bind may declare. */
export type HttpMethod = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

/**
 * The http bind of one endpoint: the path it answers — under the layer's own namespace
 * `/api/apis/…` — the method it answers, and the one-line summaries the listing shows.
 * Required when `http` binds with options.
 */
export interface HttpBindOptions {
  /** `/api/apis/…` — the path, under the layer's namespace. */
  path: string;
  /** The method the endpoint answers; the default is POST. */
  method?: HttpMethod;
  /** The one-line summaries the listing shows, per language. */
  summary: CliCommandSummary;
}

/** The data half of one endpoint: the slot's data type (`UnifiedApiModule.endpoints`). */
export interface ApiEndpointData {
  /**
   * The endpoint's id, unique within the contributing package. The endpoint's full key is the
   * pair `<package, apiId>` — package is the contributor the manifest names — and no two
   * endpoints may carry the same pair. The listing shows the full key, and invoke/run and the
   * default binds address the endpoint by it (`<package>/<apiId>`).
   */
  apiId: string;
  /** Whether the endpoint binds out as a cli command, and at what shape. */
  cli: boolean | CliBindOptions;
  /** Whether the endpoint binds out as an http endpoint, and at what shape. */
  http: boolean | HttpBindOptions;
}

/** One endpoint as a collected contribution carries it: the data half plus the manifest's `id`. */
export type ApiEndpointEntry = ApiEndpointData & { id: string } & JsonObject;

/**
 * The function the layer calls when the endpoint is invoked. The input and output are the
 * endpoint's own — the layer carries them opaquely, the way the CLI command contract
 * carries the commander program. A handler may be async.
 */
export type ApiEndpointHandler = (input: unknown) => unknown | Promise<unknown>;

/**
 * What a cli face's run answers with — the same shape the plugin command run surface
 * returns: the command's exit code and what it wrote.
 */
export interface ApiRunResult {
  exitCode: number;
  stdout: string;
  stderr: string;
}

/**
 * The code half as the slot delivers it: what `@Bind(entry.id)` holds. An endpoint that
 * serves http carries `handle`; one that binds cli carries `run`, which receives the
 * command's argv and answers an {@link ApiRunResult}. An endpoint binds at least one face,
 * so it carries at least one of the two.
 */
export interface ApiEndpointCode {
  /** Serves the http face: one call, one JSON answer. */
  handle?: ApiEndpointHandler;
  /** Serves the cli face: one argv, exit code and captured output. */
  run?: (args: string[]) => ApiRunResult | Promise<ApiRunResult>;
}
