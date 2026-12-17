# Security Policy

Do not expose the development server directly to the public internet. Before deployment, add authentication, TLS, request throttling, strict upload limits, image decoding safeguards, queue/concurrency limits, and audit logging.

Do not transmit camera frames to a remote inference server without explicit user consent. Keep API keys in environment variables and never commit `.env` files.

For vulnerabilities, contact the repository maintainers privately before public disclosure.
