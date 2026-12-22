"""Entry point of the scripts that start tsfast or Ray."""
import os
import sys
import traceback


def run(main) -> None:
    """Run ``main`` and leave the process: background threads of tsfast and Ray block a normal exit, also after an error."""
    code = 0
    try:
        main()
    except SystemExit as err:  # argparse, or a message
        code = err.code if isinstance(err.code, int) else int(err.code is not None)
        if isinstance(err.code, str):
            print(err.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
