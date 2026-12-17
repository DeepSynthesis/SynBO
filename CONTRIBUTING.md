# Contributing to SynBO

Thank you for your interest in contributing to **SynBO**! Contributions—including bug reports, feature requests, documentation improvements, new benchmarks, and pull requests—are warmly welcome.

## Getting Started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/SynBO.git
   cd SynBO
   ```
2. Create a Python (>= 3.10) virtual environment and install SynBO with development dependencies:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev,test]"
   ```
3. Verify your installation:
   ```bash
   synbo --version
   ```

## Development Workflow

1. Create a feature or bugfix branch from `main`:
   ```bash
   git checkout -b feat/your-feature-name
   ```
2. Keep changes focused and well-tested.
3. Follow the project formatting and static-check conventions:
   - Formatting: `black` (line length 88)
   - Linting: `flake8`
   - Type checking: `mypy`
4. Run relevant checks before opening a pull request.
5. Open a pull request describing the motivation, changes, and verification steps.

## Reporting Bugs & Requesting Features

- Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.md) template for reproducible bugs (include Python version, OS, minimal snippet, and full traceback).
- Use the [Feature Request](.github/ISSUE_TEMPLATE/feature_request.md) template for new surrogates, acquisition functions, descriptor integrations, or benchmarks.

## Code of Conduct

Participation in this project is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).

## License

By contributing to SynBO, you agree that your contributions will be licensed under the [MIT License](LICENSE).
