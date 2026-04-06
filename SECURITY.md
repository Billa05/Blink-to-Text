# Security Policy

## Supported Versions
We support and patch vulnerabilities only in the latest release of this project.  
Please upgrade to the most recent version to ensure you receive security updates.

## Reporting a Vulnerability
If you discover a security issue:
- **Do not** open a public GitHub issue.
- Email us at **workinguse5@gmail.com** with details:
  - Steps to reproduce
  - Affected dependencies or versions
  - Potential impact
  - Suggested fix (if any)

We will acknowledge within 48 hours and provide a status update within 5 business days.

## Dependency Security
This project relies on several third-party libraries:

- **Data & ML**: `numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`
- **Visualization**: `matplotlib`, `seaborn`, `plotly`
- **Web UI**: `streamlit`
- **Utilities**: `pyttsx3`, `ucimlrepo`, `joblib`

### Best Practices
- Keep all dependencies updated (`pip install -U -r requirements.txt`).
- Use trusted sources (PyPI) — avoid installing from unverified mirrors.
- Monitor CVEs for these libraries (e.g., via [GitHub Dependabot](https://docs.github.com/en/code-security/dependabot)).
- Run applications in isolated environments (virtualenv, conda, or Docker).
- Avoid exposing Streamlit apps directly to the public internet without authentication or HTTPS.

## Disclosure Policy
- We will confirm and validate reported vulnerabilities.
- Fixes will be prioritized and released promptly.
- Public disclosure will occur only after a patch is available.

---

Thank you for helping keep this project secure!
```
