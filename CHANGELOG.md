## 0.3.0

### Added

- Legacy HHC/Mankowska input normalization.
- Structured, machine-readable validation results.
- Support for Haddadene instances, `no_overlap`, and preference matrices.
- Configurable absolute floating-point tolerance with an audited `1e-12` default.

### Fixed

- Empty caregiver routes, missing cost components, and repeated input mutation.
- Simultaneous-service self-comparison.
- Multi-window selection and same-window enforcement.
- Hard constraints that previously only produced console messages.

## 0.2.1 

### Changed

- Updated homepage and repository URLs in `pyproject.toml` to point to the correct GitHub repository.
- Fixed poetry sections in `pyproject.toml` by moving to the correct `[tool.poetry]` section.
- Updated version to 0.2.1 in `pyproject.toml`.