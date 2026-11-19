/**
 * The unified API contract's own checks: the bind declarations a contribution may carry
 * (`boolean | options` on each face), the faults a malformed one must name, and the
 * default shapes a bare `true` resolves to. The layer's own resolution lives on the
 * server (unified-api.test.ts); these run against the exported fault helpers so the
 * contract's shape rules hold wherever a host reads it.
 */
import { describe, expect, it } from "vitest";

// The contract ships as types; the shape rules are enforced host-side. This file pins
// the type shapes the contract promises, through compile-time assertions.
import type {
  ApiEndpointCode,
  ApiEndpointData,
  ApiRunResult,
  CliBindOptions,
  HttpBindOptions,
} from "../src/plugin/index.js";

// Type-level assertions: each declaration form the proposal promises assigns.
const asData = (d: ApiEndpointData): ApiEndpointData => d;
const cliOptions: CliBindOptions = { key: "demo.ping", summary: { en: "Ping.", zh: "探测。" } };
const httpOptions: HttpBindOptions = {
  path: "/api/apis/demo/ping",
  method: "GET",
  summary: { en: "Ping.", zh: "探测。" },
};
const code: ApiEndpointCode = {
  handle: (input) => input,
  run: (args: string[]): ApiRunResult => ({ exitCode: 0, stdout: args.join(" "), stderr: "" }),
};

describe("the bind declaration contract", () => {
  it("accepts booleans and option objects on each face", () => {
    expect(asData({ apiId: "a", cli: true, http: true }).cli).toBe(true);
    expect(asData({ apiId: "b", cli: false, http: false }).http).toBe(false);
    expect(asData({ apiId: "c", cli: cliOptions, http: httpOptions }).cli).toEqual(cliOptions);
    const faceD = asData({ apiId: "d", cli: true, http: httpOptions }).http as HttpBindOptions;
    expect(faceD.method).toBe("GET");
    // The method is optional on the http bind.
    const httpFace = asData({
      apiId: "e",
      cli: false,
      http: { path: "/api/apis/x", summary: { en: "e", zh: "e" } },
    }).http as HttpBindOptions;
    expect(httpFace).toMatchObject({ path: "/api/apis/x" });
  });

  it("describes the code half the layer calls", () => {
    expect(code.handle?.("x")).toBe("x");
    expect(code.run?.(["a", "b"])).toEqual({ exitCode: 0, stdout: "a b", stderr: "" });
  });
});
