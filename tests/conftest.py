def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_numeric_backend: exercises live GP fitting and requires a healthy numerical runtime",
    )
