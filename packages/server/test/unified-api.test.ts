/**
 * The unified API layer: what one registration binds out, and what the layer refuses.
 * `UnifiedApiModule` is wired by hand — the point is the resolution of the binds and
 * the routes over them, not the tree around them.
 *
 * - An endpoint contributed with both binds shows in the listing with both shapes.
 * - `true` binds a face at its default shape; `false` leaves it unbound.
 * - invoke answers an endpoint's handle; run answers its run.
 * - A declaration that cannot bind is named and skipped; the rest read on.
 * - The same path or command key contributed twice: the later one skipped.
 */
import { describe, expect, it } from "vitest";
import { wire } from "@prismshadow/penguin-core/kernel";
import type { ClassCtx, Contributed } from "@prismshadow/penguin-core/kernel";
import type { ApiEndpointCode } from "@prismshadow/penguin-core/plugin";
import { UnifiedApiModule } from "../src/api/contributions.js";
import type { UnifiedApi, UnifiedApiEndpoint } from "../src/api/contributions.js";

/** A code half with both halves, each echoing its input. */
function code(partial: Partial<ApiEndpointCode>): ApiEndpointCode {
  return {
    handle: (input) => ({ served: input }),
    run: (args: string[]) => ({ exitCode: 0, stdout: args.join(" "), stderr: "" }),
    ...partial,
  };
}

/** One contribution as the slot delivers it. */
function contributed(
  id: string,
  data: Record<string, unknown>,
  partial?: Partial<ApiEndpointCode>,
): Contributed {
  return { id, from: "test", data, code: code(partial ?? {}) } as unknown as Contributed;
}

/** Boots the module over the given contributions and returns its api. */
function boot(contributions: Contributed[]): { api: UnifiedApi } {
  const m = wire(UnifiedApiModule, {});
  m.setup({ contributions: { endpoints: contributions } } as unknown as ClassCtx);
  return { api: m.unifiedApi };
}

const HTTP_OPTIONS = {
  path: "/api/apis/demo/ping",
  method: "GET" as const,
  summary: { en: "Ping.", zh: "探测。" },
};
const CLI_OPTIONS = { key: "demo.ping", summary: { en: "Ping.", zh: "探测。" } };

describe("the unified api layer", () => {
  it("lists an endpoint with both binds as declared", () => {
    const { api } = boot([
      contributed("demo", { apiId: "ping", cli: CLI_OPTIONS, http: HTTP_OPTIONS }),
    ]);
    const list = api.list();
    expect(list).toHaveLength(1);
    expect(list[0]!.http).toMatchObject({ method: "GET", path: "/api/apis/demo/ping" });
    expect(list[0]!.cli).toMatchObject({ key: "demo.ping" });
  });

  it("binds a bare true at the default shape and false not at all", () => {
    const { api } = boot([contributed("demo", { apiId: "echo", cli: true, http: false })]);
    const e: UnifiedApiEndpoint = api.list()[0]!;
    expect(e.http).toBeUndefined();
    expect(e.cli).toMatchObject({ key: "test/echo" });
    expect(e.run).toBeTypeOf("function");
    expect(e.handle).toBeUndefined();
  });

  it("serves invoke by path and run by command key", async () => {
    const { api } = boot([
      contributed("demo", { apiId: "ping", cli: CLI_OPTIONS, http: HTTP_OPTIONS }),
    ]);
    expect(await api.invoke("/api/apis/demo/ping", "x")).toEqual({ served: "x" });
    expect(await api.invoke("/api/apis/none", "x")).toBeNull();
    expect(await api.run("demo.ping", ["a", "b"])).toEqual({
      exitCode: 0,
      stdout: "a b",
      stderr: "",
    });
    expect(await api.run("nope", [])).toBeNull();
  });

  it("names and skips a declaration that cannot bind, and reads the rest on", () => {
    const { api } = boot([
      contributed("demo", {
        id: "bad.path",
        cli: false,
        http: { path: "/outside/ping", summary: { en: "p", zh: "p" } },
      }),
      contributed("demo", {
        id: "bad.key",
        cli: { key: "Bad Key", summary: { en: "k", zh: "k" } },
        http: false,
      }),
      contributed("demo", {
        id: "bad.method",
        cli: false,
        http: { path: "/api/apis/bad", method: "BREW", summary: { en: "m", zh: "m" } },
      }),
      contributed("demo", { apiId: "bad.face", cli: "yes", http: 1 }),
      contributed("demo", { apiId: "ok.one", cli: true, http: true }),
    ]);
    const names = api.list().map((e) => e.name);
    expect(names).toEqual(["test/ok.one"]);
  });

  it("skips a second bind of the same path, command key, or full key", () => {
    const { api } = boot([
      contributed("demo", { apiId: "first", cli: CLI_OPTIONS, http: HTTP_OPTIONS }),
      contributed("other", { apiId: "second", cli: CLI_OPTIONS, http: HTTP_OPTIONS }),
      // The same full key `<package, apiId>` contributed twice: the later one skipped.
      contributed("demo", { apiId: "first", cli: false, http: true }),
    ]);
    expect(api.list().map((e) => e.name)).toEqual(["test/first"]);
  });

  it("requires the code half a bound face calls", () => {
    const { api } = boot([
      contributed(
        "no.handle",
        { apiId: "no.handle", cli: false, http: HTTP_OPTIONS },
        { handle: undefined },
      ),
      contributed("demo", { apiId: "no.run", cli: CLI_OPTIONS, http: false }, { run: undefined }),
      contributed("demo", { apiId: "good", cli: true, http: true }),
    ]);
    expect(api.list().map((e) => e.name)).toEqual(["test/good"]);
  });
});
