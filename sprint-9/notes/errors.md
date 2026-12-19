# Sprint 9 Error Log

- Initial `pytest` run failed because `pip install -e ".[dev]"` and `pytest` were started in parallel; tests began before editable installation finished.
- Resolved by rerunning `pytest` after installation completed.
