/**
 * The Agent auth role templates: the fixed standings a user picks from when granting an Agent
 * access. A role binds a SCOPE over the unified API layer's endpoints — the layer's endpoints
 * are addressed by their full key `<package>/<apiId>`, and authorization is per endpoint key,
 * which covers both bind faces at once (the CLI face reaches the server over HTTP too, so one
 * per-endpoint check governs http and cli alike). Four templates, deliberately not extensible
 * from the outside — a new standing is a code change, so the sets a session can run under are
 * always the ones this file names.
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
 * The roles whose sessions may reach EVERY endpoint the layer holds, the granted set aside.
 * The other roles are bounded to exactly the api keys granted to the Agent
 * (`<package>/<apiId>` strings, the listing's names).
 */
export const ALL_ENDPOINT_ROLES: readonly AgentAuthRole[] = ["admin", "full-permissions"];

/** Whether the role reaches every endpoint without its granted set naming it. */
export function roleSpansAllEndpoints(role: AgentAuthRole): boolean {
  return ALL_ENDPOINT_ROLES.includes(role);
}

/** Whether the role carries the Agent's own API settings and keys. */
export function roleHasAgentApi(role: AgentAuthRole): boolean {
  return role === "system-maintainer" || role === "full-permissions";
}
