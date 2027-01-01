#!/usr/bin/env python3
"""hf_resume.py: `torchrun … hf_resume.py <module> <args>…` runs as `-m <module>`, but a Trainer.train call without
resume_from_checkpoint continues from $PAI_RESUME_FROM, the checkpoint of the attempt before a Spot interruption. The
bench reads the [pai-resume] line for result.json (docs/design/spot-resume.md).
"""

from __future__ import annotations

import functools
import os
import runpy
import sys


def patch(trainer_cls, environ=os.environ) -> None:
    """Make $PAI_RESUME_FROM the default resume_from_checkpoint of trainer_cls.train."""
    train = trainer_cls.train

    @functools.wraps(train)
    def wrapped(self, resume_from_checkpoint=None, *args, **kwargs):
        if resume_from_checkpoint is None and environ.get("PAI_RESUME_FROM"):
            resume_from_checkpoint = environ["PAI_RESUME_FROM"]
            print(f"[pai-resume] Trainer.train resumes from {resume_from_checkpoint}", flush=True)
        return train(self, resume_from_checkpoint, *args, **kwargs)

    trainer_cls.train = wrapped


def main(argv: list[str]) -> int:
    if not argv or argv[0].startswith("-"):
        print("usage: hf_resume.py <module> [args...]", file=sys.stderr)
        return 2
    sys.path[0] = os.getcwd()  # as python -m does: the working directory, not the directory of this file
    import transformers

    patch(transformers.Trainer)
    sys.argv = list(argv)
    runpy.run_module(argv[0], run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
