"""The ``soundspy`` command-line interface (development, data and training jobs).

One module per subcommand (``*_cmd.py``), each exposing ``register(subparsers)``;
``main.py`` wires them into a single argparse dispatcher.
"""
