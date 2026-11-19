/**
 * The unified API layer: modules and plugins contribute endpoints here, and the layer
 * binds them out on two faces — an HTTP endpoint and a CLI command — from one
 * registration.
 *
 * An endpoint is ONE contribution of a `@Component` (or `@Module`) class: the
 * `contributes["ApiLayerModule.endpoints"]` entry is its data half (its name plus the
 * `cli` / `http` bind declarations, `boolean | <options>` each) and the
 * `@Bind(entry.id)` field is its code half — the same class shape the sandbox backends
 * and the plugin CLI commands are written with. The contract types live in
 * `@prismshadow/penguin-core/plugin` (core/src/api.ts). There is no second registration
 * path: a platform module and a plugin package both write a manifest entry.
 *
 * Authorization is the layer's own cross-cutting, not a per-endpoint field: the group
 * this layer mounts answers only an authenticated caller, its invoking surfaces are
 * admin-only, and every endpoint bound out through the layer is reached through them —
 * nothing the layer serves is public, and nothing outside the layer is widened.
 */
import { Hono } from "hono";
import { Bind, Interface, Module, Provide, Use } from "@prismshadow/penguin-core/kernel";
import type { ClassCtx, Contributed, Slot } from "@prismshadow/penguin-core/kernel";
import type {
  ApiEndpointCode,
  ApiEndpointData,
  ApiRunResult,
} from "@prismshadow/penguin-core/plugin";
import { cliCommandKeyFault } from "@prismshadow/penguin-core/cli";
import type { CliCommandSummary } from "@prismshadow/penguin-core/cli";
import type { AppEnv } from "../auth/middleware.js";
import { bearerToken } from "../auth/middleware.js";
import type { AgentAuth } from "../mechanisms/agent-auth.js";
import { HttpError } from "../http/errors.js";
import { badRequest, readJson, requireString } from "../http/validate.js";
import type {
  ApiEndpointsResponse,
  ApiFaceInfo,
  ApiInvokeResponse,
  ApiRunResponse,
} from "../api/types.js";

/** The methods an endpoint's http bind may declare (`HttpBindOptions.method`). */
const METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"] as const;

/** The layer's http namespace: every declared path must live under it. */
const NAMESPACE = "/api/apis/";

/** Whether a path is shaped the way the layer answers it: under `/api/apis/`, no trailing slash, no query. */
function httpPathFault(path: string): string | null {
  if (!path.startsWith(NAMESPACE)) {
    return `'${path}' must live under the layer's namespace '${NAMESPACE}…'`;
  }
  if (path.endsWith("/")) {
    return `'${path}' must not end with a slash`;
  }
  if (path.includes("?")) {
    return `'${path}' must not carry a query string`;
  }
  return null;
}

/** A summary as the contributor declares it, checked: both languages present, strings. */
function summaryFault(summary: unknown, where: string): string | null {
  const s = summary as CliCommandSummary | undefined;
  if (typeof s?.en !== "string" || typeof s?.zh !== "string") {
    return `'${where}' carries no per-language summary ({ en, zh })`;
  }
  return null;
}

/** One endpoint as a collected contribution carries it: the data half plus the contributor. */
interface Collected {
  readonly from: string;
  readonly data: ApiEndpointData;
  readonly code: ApiEndpointCode;
}

/** One endpoint with its binds resolved: the faces it is bound out on, and how. */
export interface ApiEndpoint {
  /**
   * The endpoint's full key: `<package>/<apiId>` — the contributor's package plus the id its
   * data half declares. Unique; the listing shows it and invoke/run address by it.
   */
  readonly name: string;
  /** The module that contributed it. */
  readonly from: string;
  /** The http bind, when the endpoint declares one: the method and the path it answers. */
  readonly http?: { method: string; path: string; summary: CliCommandSummary };
  /** The cli bind, when the endpoint declares one: the command key and summaries. */
  readonly cli?: { key: string; summary: CliCommandSummary };
  /** Serves the http face; present when the endpoint binds http. */
  readonly handle?: ApiEndpointCode["handle"];
  /** Serves the cli face; present when the endpoint binds cli. */
  readonly run?: ApiEndpointCode["run"];
}

/** What the routes read: the layer's endpoints, resolved at boot. */
@Interface()
export abstract class Api {
  /** Every endpoint bound out through this layer, in contribution order. */
  abstract list(): readonly ApiEndpoint[];
  /** Calls the endpoint's http face with `input`; null when no endpoint answers that path. */
  abstract invoke(path: string, input: unknown): Promise<unknown | null>;
  /** Runs the endpoint's cli face with `argv`; null when no endpoint binds that key. */
  abstract run(key: string, args: string[]): Promise<ApiRunResult | null>;
}

/** The slots of the interface the layer provides — the generator reads this companion. */
export interface ApiSlots {
  /** One endpoint: its binds here, its code half bound by the contributor. */
  endpoints: Slot<ApiEndpointData, ApiEndpointCode>;
}

/** The endpoint's full key, `<package>/<apiId>`, built from the contributor and the id. */
function endpointName(from: string, apiId: string): string {
  return `${from}/${apiId}`;
}

/** Resolves a data half's binds; returns the faults the boot should name. */
function resolveBinds(c: Collected): { endpoint: ApiEndpoint } | { fault: string } {
  const faults: string[] = [];
  if (typeof c.data.apiId !== "string" || c.data.apiId.length === 0 || c.data.apiId.length > 128) {
    return { fault: `'${c.from}' declares apiId as ${JSON.stringify(c.data.apiId)} — a non-empty string` };
  }
  const name = endpointName(c.from, c.data.apiId);
  let http: ApiEndpoint["http"];
  let cli: ApiEndpoint["cli"];

  if (typeof c.data.http === "boolean") {
    // `true` binds the face at its default shape: `<package>/<apiId>` under the namespace.
    if (c.data.http)
      http = {
        method: "POST",
        path: `${NAMESPACE}${name}`,
        summary: { en: name, zh: name },
      };
  } else if (c.data.http !== null && typeof c.data.http === "object") {
    const bind = c.data.http;
    let why = httpPathFault(bind.path);
    if (why !== null) faults.push(why);
    if (!METHODS.includes(bind.method ?? "POST")) {
      faults.push(
        `'${bind.path}' declares method '${String(bind.method)}' — one of ${METHODS.join(", ")}`,
      );
    }
    why = summaryFault(bind.summary, bind.path);
    if (why !== null) faults.push(why);
    http = {
      method: bind.method ?? "POST",
      path: bind.path,
      summary: bind.summary as CliCommandSummary,
    };
  } else {
    faults.push(
      `'${name}' declares http as ${String(c.data.http)} — true, false, or an HttpBindOptions object`,
    );
  }

  if (typeof c.data.cli === "boolean") {
    // `true` binds the face at its default shape: a command keyed by the endpoint's name.
    if (c.data.cli) cli = { key: name, summary: { en: name, zh: name } };
  } else if (c.data.cli !== null && typeof c.data.cli === "object") {
    const bind = c.data.cli;
    let why = cliCommandKeyFault(bind.key);
    if (why !== null) faults.push(why);
    why = summaryFault(bind.summary, bind.key);
    if (why !== null) faults.push(why);
    cli = { key: bind.key, summary: bind.summary as CliCommandSummary };
  } else {
    faults.push(
      `'${name}' declares cli as ${String(c.data.cli)} — true, false, or a CliBindOptions object`,
    );
  }

  if (http === undefined && cli === undefined) {
    faults.push(`'${name}' binds neither face — an endpoint binds at least one`);
  }
  if (http !== undefined && typeof c.code?.handle !== "function") {
    faults.push(`'${name}' binds http but its code half carries no handle()`);
  }
  if (cli !== undefined && typeof c.code?.run !== "function") {
    faults.push(`'${name}' binds cli but its code half carries no run()`);
  }
  if (faults.length > 0) return { fault: faults.join("; ") };
  return {
    endpoint: {
      name: name,
      from: c.from,
      ...(http !== undefined ? { http, handle: c.code.handle } : {}),
      ...(cli !== undefined ? { cli, run: c.code.run } : {}),
    },
  };
}

/** The response body of the listing, from the resolved endpoints. */
function endpointInfo(e: ApiEndpoint): ApiEndpointsResponse["endpoints"][number] {
  const http: ApiFaceInfo =
    e.http === undefined
      ? false
      : { method: e.http.method, path: e.http.path, summary: e.http.summary };
  const cli: ApiFaceInfo =
    e.cli === undefined ? false : { key: e.cli.key, summary: e.cli.summary };
  return { name: e.name, http, cli } as ApiEndpointsResponse["endpoints"][number];
}

/**
 * The routes the layer serves, over the resolved endpoints. The layer's one gate accepts a
 * signed-in user or an Agent auth session presented as a Bearer; an Agent caller passes only
 * when the permission set derived from its Agent's CURRENT generation carries the route's
 * permission, a user caller keeps the user standing — listing open to any signed-in user,
 * invoking and running admin-only.
 */
export function unifiedApiRoutes(
  api: Api,
  agentAuth: AgentAuth,
): Hono<AppEnv> {
  const app = new Hono<AppEnv>();

  // The layer's one auth gate: a Bearer that is either an Agent auth session (permissions
  // re-derived from the Agent's CURRENT generation) or an already-authenticated caller.
  // Every route below reaches the layer only through it.
  app.use("*", async (c, next) => {
    const bearer = bearerToken(c.req.header("authorization"));
    if (bearer !== null) {
      const ctx = agentAuth.authenticate(bearer, new Date());
      if (ctx !== null) {
        c.set("agentAuth", ctx);
        await next();
        return;
      }
    }
    await next();
  });

  /**
   * The caller's per-endpoint check: an Agent context needs the endpoint's key
   * (`<package>/<apiId>`) in its granted set — or a role whose scope spans every endpoint.
   * One check governs both bind faces: the CLI face reaches the server over HTTP too. A
   * signed-in user passes — the layer keeps its user standing, nothing widened.
   */
  const requireEndpoint = (c: { var: AppEnv["Variables"] }, endpoint: string): void => {
    const agent = c.var.agentAuth;
    if (agent === undefined) return;
    const g = agent.grant;
    if (g.allEndpoints || g.apiIds.includes(endpoint)) return;
    throw new HttpError(
      403,
      "permission_required",
      `This session is not granted the endpoint '${endpoint}'.`,
    );
  };

  app.get("/", (c) =>
    c.json({
      endpoints: api.list().map(endpointInfo),
    } satisfies ApiEndpointsResponse),
  );

  app.post("/invoke", async (c) => {
    const body = await readJson(c);
    const endpoint = requireString(body, "endpoint", { minLen: 1, maxLen: 256 });
    requireEndpoint(c, endpoint);
    const input = (body as { input?: unknown }).input;
    const e = api.list().find((x) => x.name === endpoint && x.handle !== undefined);
    if (e === undefined) {
      throw new HttpError(404, "unknown_endpoint", `No endpoint named '${endpoint}' binds http.`);
    }
    return c.json({ result: await e.handle!(input) } satisfies ApiInvokeResponse);
  });

  app.post("/run", async (c) => {
    const body = await readJson(c);
    const endpoint = requireString(body, "endpoint", { minLen: 1, maxLen: 256 });
    requireEndpoint(c, endpoint);
    const args = (body as { args?: unknown }).args;
    if (!Array.isArray(args) || !args.every((a) => typeof a === "string")) {
      throw badRequest("args must be an array of strings.");
    }
    const out = await api.run(endpoint, args);
    if (out === null) {
      throw new HttpError(404, "unknown_endpoint", `No endpoint named '${endpoint}' binds cli.`);
    }
    return c.json({ ...(out as ApiRunResult) } satisfies ApiRunResponse);
  });

  return app;
}

/**
 * Owns the endpoint slot; serves the layer at /api/apis. The contributions are read off
 * the slot at boot; a declaration that cannot bind is named with its contribution and
 * skipped, the rest read on — the policy every contribution reader takes.
 */
@Module({
  contributes: {
    "HttpModule.routes": [
      {
        id: "ApiRoutes.routes",
        prefix: "/api/apis",
        auth: "user",
        order: 67,
      },
    ],
  },
})
export class ApiLayerModule {
  @Provide() unifiedApi!: Api;
  @Use() private readonly agentAuth!: AgentAuth;
  @Bind("ApiRoutes.routes") routes!: Hono<AppEnv>;

  setup({ contributions }: ClassCtx) {
    // The kernel checked each entry against the slot's data type at boot; the binds are
    // resolved here, where a fault is named and skipped.
    const collected: Collected[] = (contributions.endpoints ?? []).map((c: Contributed) => ({
      from: c.from,
      data: c.data as unknown as ApiEndpointData,
      code: (c.code ?? {}) as ApiEndpointCode,
    }));
    const endpoints: ApiEndpoint[] = [];
    for (const c of collected) {
      const resolved = resolveBinds(c);
      if ("fault" in resolved) {
        console.warn(`[unified-api] skipped: ${resolved.fault}`);
        continue;
      }
      const e = resolved.endpoint;
      const clash =
        endpoints.find(
          (x) =>
            e.http !== undefined &&
            x.http !== undefined &&
            x.http.path === e.http.path &&
            x.http.method === e.http.method,
        ) ??
        endpoints.find(
          (x) => e.cli !== undefined && x.cli !== undefined && x.cli.key === e.cli.key,
        ) ??
        endpoints.find((x) => x.name === e.name);
      if (clash !== undefined) {
        console.warn(
          `[unified-api] '${c.from}' contribution '${e.name}' skipped: '${e.http?.path ?? e.cli?.key ?? e.name}' is already bound by '${clash.name}'`,
        );
        continue;
      }
      endpoints.push(e);
    }
    const list = (): readonly ApiEndpoint[] => endpoints;
    this.unifiedApi = {
      list,
      invoke: async (path, input) => {
        const e = endpoints.find(
          (x) => x.http !== undefined && x.http.path === path && x.handle !== undefined,
        );
        return e === undefined ? null : ((await e.handle!(input)) as unknown);
      },
      run: async (key, args) => {
        const e = endpoints.find(
          (x) => x.cli !== undefined && x.cli.key === key && x.run !== undefined,
        );
        return e === undefined ? null : ((await e.run!(args)) as ApiRunResult);
      },
    };
    this.routes = unifiedApiRoutes(this.unifiedApi, this.agentAuth);
  }
}
