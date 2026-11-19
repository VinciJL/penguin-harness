/**
 * The Agent auth role templates: the fixed permission sets a user picks from when granting an
 * Agent access, and the authority each set carries. Four templates, deliberately not
 * extensible from the outside — a new standing is a code change, so the sets a session can
 * run under are always the ones this file names.
 */
import { Interface } from "@prismshadow/penguin-core/kernel";

/** The fixed role templates, as stored and as surfaces show them. */
export const AGENT_AUTH_ROLES = [
  "general",
  "system-maintainer",
  "admin",
  "full-permissions",
] as const;

export type AgentAuthRole = (typeof AGENT_AUTH_ROLES)[number];

/** The role a newly created Agent's session runs under, absent an explicit grant. */
export const DEFAULT_AGENT_AUTH_ROLE: AgentAuthRole = "general";

/**
 * What a role may reach. A permission names one surface of the unified API layer
 * (`unified-api:invoke`, `unified-api:run`, `unified-api:list`) or a service area
 * (`agent-api:*`). The layer checks membership; a permission not listed is refused.
 */
export type AgentPermission =
  | "unified-api:list"
  | "unified-api:invoke"
  | "unified-api:run"
  | "agent-api:settings"
  | "agent-api:keys";

/** The authority of each fixed template, in ascending order. */
export const ROLE_PERMISSIONS: Record<AgentAuthRole, readonly AgentPermission[]> = {
  /** A working Agent: reads the listing, invokes contributed endpoints. */
  general: ["unified-api:list", "unified-api:invoke"],
  /** Ones that keep the platform up: plus the Agent's own API settings and keys. */
  "system-maintainer": [
    "unified-api:list",
    "unified-api:invoke",
    "agent-api:settings",
    "agent-api:keys",
  ],
  /** The standing the built-in admin carries over the unified API: invoke and run. */
  admin: ["unified-api:list", "unified-api:invoke", "unified-api:run"],
  /** Everything this build grants, named explicitly. */
  "full-permissions": [
    "unified-api:list",
    "unified-api:invoke",
    "unified-api:run",
    "agent-api:settings",
    "agent-api:keys",
  ],
};

/** Whether the role carries the permission. Unknown permissions are always false. */
export function roleHas(role: AgentAuthRole, permission: AgentPermission): boolean {
  return ROLE_PERMISSIONS[role].includes(permission);
}

/** The mechanism the auth service implements; the repo (db/repos/agent-auth-sessions.ts) stores it. */
@Interface()
export abstract class AgentAuthPermissions {
  /** The permission set the Agent's CURRENT generation and role derive to. */
  abstract permissionsOf(projectId: string, agentId: string): readonly AgentPermission[];
}
