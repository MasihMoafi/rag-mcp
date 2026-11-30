# Security policy

Please report vulnerabilities through GitHub's private vulnerability
reporting for this repository. Do not open a public issue, pull request
or discussion for an unpatched vulnerability.

Include:

- the affected commit or released `ragmcp-cli` version;
- the command, MCP tool or configuration involved;
- whether local files, credentials, indexes or network providers are at
  risk;
- a minimal reproduction using synthetic documents rather than private
  data.

rag-mcp is designed to keep source files and indexes local. Reports
about unintended filesystem access, scope bypasses, credential exposure,
unsafe MCP input handling or unexpected network transmission are treated
as security-sensitive.

There is no separate security email address. If private vulnerability
reporting is unavailable, open a minimal public issue asking for a
private contact channel without including exploit details.
