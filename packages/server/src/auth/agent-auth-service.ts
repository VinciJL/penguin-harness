/**
 * The Agent auth service: issuing Agent sessions, authenticating a presented token, and the
 * permission set a request runs under. One service over the repo — the issuing point the
 * Agent-creation path calls, the authenticator the unified API layer's gate reads, and the
 * re-derivation point that keeps a live session's permissions CURRENT with the Agent's
 * generation instead of frozen at its issue time.
 */
import { Component, Use } from "@prismshadow/penguin-core/kernel";
import type { AgentAuth, AgentAuthSessions } from "../mechanisms/agent-auth.js";
import type {
  AgentAuthGenerationRow,
  AgentAuthSessionRow,
} from "../db/repos/agent-auth-sessions.js";
import { agentSessionTokenHash } from "../db/repos/agent-auth-sessions.js";
import {
  DEFAULT_AGENT_AUTH_ROLE,
  ROLE_PERMISSIONS,
  roleHas,
  type AgentAuthRole,
  type AgentPermission,
} from "./agent-roles.js";

/** How long an Agent session lives; the Agent re-derives nothing about this — it is a lease. */
export const AGENT_SESSION_TTL_MS = 30 * 24 * 60 * 60_000;

/** The authenticated caller the unified API layer's gate receives. */
export interface AgentAuthContext {
  projectId: string;
  agentId: string;
  role: AgentAuthRole;
  generation: number;
  permissions: readonly AgentPermission[];
}

@Component()
export class AgentAuthService implements AgentAuth {
  @Use() private readonly agentAuthSessions!: AgentAuthSessions;
  /** The Agent's permission set, derived at its CURRENT generation and role. */
  @Use() private readonly agentAuthPermissions!: AgentAuthPermissions;
  /** The Agent's auth-session issue/authenticate face, as consumers require it. */
  @Provide() agentAuth!: AgentAuth;

  /**
   * Issues the Agent's session. Called when the Agent is created (and by the re-issue path);
   * the raw token goes back once — the caller stores it where the Agent can reach and nothing
   * else does. The session stamps the Agent's CURRENT generation, whatever the caller asked.
   */
  issueSession(projectId: string, agentId: string, now: Date): {
    token: string;
    expiresAt: string;
    generation: number;
    role: AgentAuthRole;
  } {
    const out = this.agentAuthSessions.issue({
      projectId,
      agentId,
      role: DEFAULT_AGENT_AUTH_ROLE,
      generation: 0,
      now,
      ttlMs: AGENT_SESSION_TTL_MS,
    });
    const current = this.agentAuthSessions.generationOf(projectId, agentId);
    return { ...out, role: current?.role ?? DEFAULT_AGENT_AUTH_ROLE };
  }

  /**
   * The permission set the Agent runs under RIGHT NOW, from its CURRENT generation — the
   * session's own stamped generation names where it came from, nothing more.
   */
  currentPermissions(projectId: string, agentId: string): readonly AgentPermission[] {
    return this.agentAuthPermissions.permissionsOf(projectId, agentId);
  }

  /** Whether the CURRENT set carries the permission. */
  hasPermission(projectId: string, agentId: string, permission: AgentPermission): boolean {
    return this.currentPermissions(projectId, agentId).includes(permission);
  }

  /** The Agent's CURRENT generation row; null before its first session. */
  generationOf(projectId: string, agentId: string): AgentAuthGenerationRow | null {
    return this.agentAuthSessions.generationOf(projectId, agentId);
  }

  /**
   * Authenticates a presented Bearer: the session must exist and be unexpired; the context
   * it answers with carries the Agent's CURRENT role and generation and the set derived
   * from them — a session issued at an older generation reads the new one here.
   */
  authenticate(bearer: string, now: Date): AgentAuthContext | null {
    const row: AgentAuthSessionRow | null = this.agentAuthSessions.findByTokenHash(
      agentSessionTokenHash(bearer),
    );
    if (row === null) return null;
    if (row.expiresAt <= now.toISOString()) return null;
    const current = this.agentAuthSessions.generationOf(row.projectId, row.agentId);
    if (current === null) return null;
    this.agentAuthSessions.touch(row.tokenHash, now.toISOString());
    const permissions = this.agentAuthPermissions.permissionsOf(row.projectId, row.agentId);
    return {
      projectId: row.projectId,
      agentId: row.agentId,
      role: current.role,
      generation: current.generation,
      permissions,
    };
  }

  /** Whether the context carries the permission — the gate's one check. */
  static allows(ctx: AgentAuthContext, permission: AgentPermission): boolean {
    return roleHas(ctx.role, permission) && ctx.permissions.includes(permission);
  }

  /** Drops the Agent's sessions (the Agent is archived); the mechanism drops the row set too. */
  revokeAll(projectId: string, agentId: string): void {
    this.agentAuthSessions.deleteByAgent(projectId, agentId);
  }
}

/** Derives the permission set from the Agent's CURRENT generation row — the one reader of the pair. */
@Component()
export class AgentAuthPermissionProvider implements AgentAuthPermissions {
  @Use() private readonly agentAuthSessions!: AgentAuthSessions;

  permissionsOf(projectId: string, agentId: string): readonly AgentPermission[] {
    const current = this.agentAuthSessions.generationOf(projectId, agentId);
    if (current === null) return [];
    return ROLE_PERMISSIONS[current.role];
  }
}
