/**
 * The Agent auth role templates: the fixed permission sets a user picks from when granting an
 * Agent access, and the authority each set carries over the unified API layer's two bind
 * faces. Four templates, deliberately not extensible from the outside — a new standing is a
 * code change, so the sets a session can run under are always the ones this file names.
 */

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
 * What a role may reach: one permission per bind face of the unified API layer, named by the
 * face the endpoint declares — `http:invoke` serves a contributed endpoint's HTTP bind
 * (`http: boolean | HttpBindOptions`), `cli:run` serves its CLI bind
 * (`cli: boolean | CliBindOptions`), and `agent-api:*` reaches the Agent's own API settings
 * and keys. The layer's gate checks the face the request reaches; a face the role does not
 * name is refused.
 */
export type AgentPermission =
  | "http:invoke"
  | "cli:run"
  | "agent-api:settings"
  | "agent-api:keys";

/** The authority of each fixed template, in ascending order. */
export const ROLE_PERMISSIONS: Record<AgentAuthRole, readonly AgentPermission[]> = {
  /** A working Agent: serves the HTTP binds of contributed endpoints. */
  general: ["http:invoke"],
  /** Ones that keep the platform up: plus the Agent's own API settings and keys. */
  "system-maintainer": [
    "http:invoke",
    "cli:run",
    "agent-api:settings",
    "agent-api:keys",
  ],
  /** The standing the built-in admin carries over the layer: both bind faces. */
  admin: ["http:invoke", "cli:run"],
  /** Everything this build grants, named explicitly. */
  "full-permissions": [
    "http:invoke",
    "cli:run",
    "agent-api:settings",
    "agent-api:keys",
  ],
};

/** Whether the role carries the permission. Unknown permissions are always false. */
export function roleHas(role: AgentAuthRole, permission: AgentPermission): boolean {
  return ROLE_PERMISSIONS[role].includes(permission);
}
