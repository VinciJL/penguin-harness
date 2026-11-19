/**
 * The Agent auth service over its repo: the grant a session runs under is per endpoint key
 * (`<package>/<apiId>`, both bind faces governed by the one check — the CLI face reaches the
 * server over HTTP too), re-derived at the Agent's CURRENT generation, so a role or grant
 * change hot-reloads without re-issue and no stale grant outlives one request.
 */
import { describe, expect, it } from "vitest";
import { wire } from "@prismshadow/penguin-core/kernel";
import { AgentAuthService, AgentAuthPermissionProvider } from "../src/auth/agent-auth-service.js";
import { AgentAuthSessionsRepo } from "../src/db/repos/agent-auth-sessions.js";
import { AgentAuthSessions } from "../src/mechanisms/agent-auth.js";
import { AgentAuthPermissions } from "../src/mechanisms/agent-auth.js";
import type { Db } from "../src/hmr/capabilities.js";

/** A Db double over an in-memory schema-less store: the repo runs raw SQL, so a real sqlite. */
function dbDouble(): Db {
  const { DatabaseSync } = require("node:sqlite") as typeof import("node:sqlite");
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(`
    CREATE TABLE agent_auth_sessions (
      token_hash TEXT PRIMARY KEY, project_id TEXT NOT NULL, agent_id TEXT NOT NULL,
      role TEXT NOT NULL, generation INTEGER NOT NULL, created_at TEXT NOT NULL,
      expires_at TEXT NOT NULL, last_used_at TEXT
    );
    CREATE TABLE agent_auth_generations (
      project_id TEXT NOT NULL, agent_id TEXT NOT NULL, generation INTEGER NOT NULL,
      role TEXT NOT NULL, allowed_apis TEXT NOT NULL DEFAULT '[]', PRIMARY KEY (project_id, agent_id)
    );
  `);
  return {
    prepare: (sql: string) => sqlite.prepare(sql) as never,
    exec: (sql: string) => sqlite.exec(sql),
  } as unknown as Db;
}

function service() {
  const db = dbDouble();
  const repo = wire(AgentAuthSessionsRepo, {});
  (repo as unknown as { db: Db }).db = db;
  const provider = wire(AgentAuthPermissionProvider, {});
  (provider as unknown as { agentAuthSessions: AgentAuthSessions }).agentAuthSessions = repo;
  const auth = wire(AgentAuthService, {});
  const a = auth as unknown as {
    agentAuthSessions: AgentAuthSessions;
    agentAuthPermissions: AgentAuthPermissions;
  };
  a.agentAuthSessions = repo;
  a.agentAuthPermissions = provider;
  return { auth, repo };
}

const NOW = new Date("2026-11-19T00:00:00Z");

describe("the agent auth service", () => {
  it("issues a session and grants per endpoint key; admin spans every endpoint", () => {
    const { auth, repo } = service();
    const { token } = auth.issueSession("p", "a", NOW);
    // general starts with an empty granted set: no endpoint passes.
    expect(auth.allowsEndpoint("p", "a", "demo/ping")).toBe(false);
    const ctx = auth.authenticate(token, NOW)!;
    expect(ctx.grant.role).toBe("general");
    expect(ctx.grant.allEndpoints).toBe(false);
    // Grant one endpoint key; the same token re-derives it without re-issue.
    repo.bumpGeneration("p", "a", "general", ["demo/ping"], 1);
    expect(auth.allowsEndpoint("p", "a", "demo/ping")).toBe(true);
    expect(auth.allowsEndpoint("p", "a", "other/echo")).toBe(false);
    expect(auth.authenticate(token, NOW)!.grant.apiIds).toEqual(["demo/ping"]);
    // The admin role spans every endpoint, granted set aside.
    repo.bumpGeneration("p", "a", "admin", [], 2);
    expect(auth.allowsEndpoint("p", "a", "other/echo")).toBe(true);
  });

  it("refuses an unknown token and drops everything of an archived Agent", () => {
    const { auth, repo } = service();
    const { token } = auth.issueSession("p", "a", NOW);
    expect(auth.authenticate("nope", NOW)).toBeNull();
    auth.revokeAll("p", "a");
    expect(auth.authenticate(token, NOW)).toBeNull();
    expect(auth.generationOf("p", "a")).toBeNull();
  });
});
