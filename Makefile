# Physical AI Toolchain for Autonomous Vehicles on AWS: the offline checks and the set-up that runs before the pai CLI.
#   make / make help     these lines (it runs nothing)
#   make prerequisites   read-only: the tools that the set-up and the CLI need, with how to fix each
#   make bootstrap       uv, .venv with the pinned Python, requirements-dev.txt and the CLI, the CDK CLI, the git hook
#   make test / nag      the offline tests and cdk-nag; they never call AWS (app.py is synthesised with a dummy account)
# The set-up targets use the system python3 of any version: the check names what is missing.
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help test nag prerequisites bootstrap

# First, so a plain make prints the header and runs nothing
help:
	@sed -n 's/^#   //p' Makefile

# Four workers stay within a laptop's memory. Keep the options equal to PARALLEL in pipeline_cli/commands/dev.py.
# PYTEST_ARGS="-n 0" runs one process
test:
	$(PYTHON) -m pytest -n auto --maxprocesses 4 --dist loadfile $(PYTEST_ARGS)

nag:
	PAI_REQUIRE_NAG=1 $(PYTHON) -m pytest tests/test_synth.py -k cdk_nag -v $(PYTEST_ARGS)

prerequisites:
	python3 tools/bootstrap.py check

bootstrap:
	python3 tools/bootstrap.py install
