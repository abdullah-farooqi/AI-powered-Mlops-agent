"""One validated, operator-supplied profile per native deployment."""

if __package__:
    from .contract import load_native
else:
    from contract import load_native

NATIVE = load_native()
