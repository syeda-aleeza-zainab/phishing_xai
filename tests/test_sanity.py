def test_environment_sanity():
    import sys
    # Pinned to the interpreter the project actually runs on: the repo
    # .venv is Python 3.12.3, and every result in results/ was produced
    # on 3.12 (the old 3.10 pin predates the current venv). Still an exact
    # pin on purpose: any other minor version must fail loudly here
    # instead of silently running the suite on an untested interpreter.
    assert sys.version_info[:2] == (3, 12), "Python version must be 3.12"
