/**
 * The Agent auth mechanism: what the server requires of the sessions it issues to Agents,
 * declared apart from what implements it (db/repos/agent-auth-sessions.ts).
 *
 * The same shape the user auth keeps: a server-side row per session, the raw token only in
 * the Agent's vault, the row its sha256. Issued when the Agent is created (or first needs
 * one); every session of the Agent goes when the Agent is archived. The permission set is
 * never stored with the session — each request re-derives it from the Agent's CURRENT
 * generation, so a role change hot-reloads without re-issue and no set from an older
 * generation outlives one request.
 */
import { Interface } from "@prismshadow/penguin-core/kernel";
import type { AgentAuthRole } from "../auth/agent-roles.js";
import type { AgentAuthContext } from "../auth/agent-auth-service.js";
import type { AgentPermission } from "../auth/agent-roles.js";

/** One issued session, as surfaces show it (never the raw token). */
export interface AgentAuthSessionInfo {
  projectId: string;
  agentId: string;
  role: AgentAuthRole;
  generation: number;
  createdAt: string;
  expiresAt: string;
  lastUsedAt: string | null;
}

/** One stored session with its token hash — what authentication reads. */
export interface AgentAuthSessionRow {
  tokenHash: string;
  projectId: string;
  agentId: string;
  role: AgentAuthRole;
  generation: number;
  createdAt: string;
  expiresAt: string;
  lastUsedAt: string | null;
}

/** The Agent's CURRENT generation row: what re-derivation reads. */
export interface AgentAuthGenerationRow {
  projectId: string;
  agentId: string;
  generation: number;
  role: AgentAuthRole;
}

/** The permission-set face: what AgentAuthPermissionProvider implements. */
@Interface()
export abstract class AgentAuthPermissions {
  /** The permission set the Agent's CURRENT generation and role derive to. */
  abstract permissionsOf(projectId: string, agentId: string): readonly AgentPermission[];
}

/** AgentAuthSessions: the mechanism AgentAuthSessionsRepo implements. */
@Interface()
export abstract class AgentAuthSessions {
  /** Mints a session for the Agent; the raw token leaves once, into the caller's hands. */
  abstract issue(opts: {
    projectId: string;
    agentId: string;
    role: AgentAuthRole;
    generation: number;
    now: Date;
    ttlMs: number;
  }): { token: string; expiresAt: string; generation: number };
  /** The session whose token hashes to `tokenHash`; null when none does or it is expired. */
  abstract findByTokenHash(tokenHash: string): AgentAuthSessionRow | null;
  /** The Agent's CURRENT generation row; null before its first session. */
  abstract generationOf(projectId: string, agentId: string): AgentAuthGenerationRow | null;
  /**
   * Sets the Agent's CURRENT generation and role. Every live session keeps its token but
   * re-derives its permission set from this at its next request.
   */
  abstract bumpGeneration(
    projectId: string,
    agentId: string,
    role: AgentAuthRole,
    generation: number,
  ): void;
  abstract touch(tokenHash: string, at: string): void;
  /** Drops the Agent's sessions (re-issue follows); the generation row stays. */
  abstract deleteSessionsOf(projectId: string, agentId: string): void;
  /** Drops everything of the Agent — sessions AND its generation row (the Agent is archived). */
  abstract deleteByAgent(projectId: string, agentId: string): void;
  abstract deleteExpired(at: string): void;
}

/**
 * AgentAuth: the mechanism the auth service implements — what the issue/authenticate paths
 * call, declared apart from the class that implements it (auth/agent-auth-service.ts).
 */
@Interface()
export abstract class AgentAuth {
  /** Issues the Agent's session; the raw token leaves once. */
  abstract issueSession(
    projectId: string,
    agentId: string,
    now: Date,
  ): { token: string; expiresAt: string; generation: number; role: AgentAuthRole };
  /** The permission set the Agent runs under RIGHT NOW, from its CURRENT generation. */
  abstract currentPermissions(projectId: string, agentId: string): readonly AgentPermission[];
  /** Whether the CURRENT set carries the permission. */
  abstract hasPermission(projectId: string, agentId: string, permission: AgentPermission): boolean;
  /** The Agent's CURRENT generation row; null before its first session. */
  abstract generationOf(projectId: string, agentId: string): AgentAuthGenerationRow | null;
  /**
   * Authenticates a presented Bearer; the context carries the Agent's CURRENT role,
   * generation and the set derived from them.
   */
  abstract authenticate(bearer: string, now: Date): AgentAuthContext | null;
  /** Drops the Agent's sessions AND its generation row (the Agent is archived). */
  abstract revokeAll(projectId: string, agentId: string): void;
}

/** The permission the unified API layer checks a request against. */
export type { AgentPermission };
