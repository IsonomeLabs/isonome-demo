"""Isonome Demo CLI."""
from __future__ import annotations

from pathlib import Path

import typer

app = typer.Typer(name="isonome-demo", help="Isonome Demo — Embodied AI runtime demonstration")


@app.command()
def hello_sim() -> None:
    """Run the naive mapping drift demo."""
    import asyncio
    from examples.hello_sim import main
    asyncio.run(main())


@app.command()
def hello_kernel() -> None:
    """Run the calibrated kernel correction demo."""
    import asyncio
    from examples.hello_kernel import main
    asyncio.run(main())


@app.command()
def hello_multi() -> None:
    """Run the multi-agent coordination demo."""
    import asyncio
    from examples.hello_multi_agent import main
    asyncio.run(main())


@app.command()
def init(name: str) -> None:
    """Scaffold a new robot project."""
    base = Path(name)
    if base.exists():
        typer.echo(f"Error: {name}/ already exists", err=True)
        raise typer.Exit(1)
    base.mkdir(parents=True)
    (base / "main.py").write_text('"""Robot entrypoint."""\nimport asyncio\n\nasync def main():\n    print("Hello from Isonome!")\n\nif __name__ == "__main__":\n    asyncio.run(main())\n')
    (base / "config.yaml").write_text('soma:\n  urdf_path: urdf/robot.urdf\njepa:\n  backend: openvla\n')
    (base / "urdf").mkdir()
    typer.echo(f"Scaffolded {name}/")


if __name__ == "__main__":
    app()
