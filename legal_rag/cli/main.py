from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def _get_rag(config: str | None = None):
    from legal_rag.retrieval.retriever import LegalRAG
    return LegalRAG(config_path=config)


@click.group()
@click.version_option("0.1.0", prog_name="legal-rag")
def cli():
    """Legal RAG — offline document retrieval for confidential legal files."""
    pass


# ── init ──────────────────────────────────────────────────────────────────────

@cli.command()
def init():
    """First-time setup: verify dependencies and print config location."""
    console.print(Panel.fit(
        "[bold cyan]Legal RAG — Offline Setup[/bold cyan]\n\n"
        "1. Edit [yellow]config/config.yaml[/yellow] to set your LLM backend.\n"
        "2. Run [green]legal-rag ingest <file> --matter <name>[/green] to add documents.\n"
        "3. Run [green]legal-rag query \"your question\"[/green] to ask questions.\n"
        "4. Run [green]legal-rag serve[/green] to start the web UI.\n\n"
        "[dim]All data stays on your machine. Nothing leaves.[/dim]",
        title="Welcome",
    ))

    # Check dependencies
    checks = [
        ("pdfplumber", "pip install pdfplumber"),
        ("docx", "pip install python-docx"),
        ("chromadb", "pip install chromadb"),
        ("sentence_transformers", "pip install sentence-transformers"),
        ("httpx", "pip install httpx"),
    ]
    table = Table(title="Dependency Check")
    table.add_column("Package", style="cyan")
    table.add_column("Status")

    all_ok = True
    for pkg, install_cmd in checks:
        try:
            __import__(pkg)
            table.add_row(pkg, "[green]✓ installed[/green]")
        except ImportError:
            table.add_row(pkg, f"[red]✗ missing — run: {install_cmd}[/red]")
            all_ok = False

    console.print(table)
    if all_ok:
        console.print("\n[green]All dependencies installed. Ready to use.[/green]")
    else:
        console.print("\n[yellow]Install missing packages above, then re-run.[/yellow]")
        sys.exit(1)


# ── ingest ────────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--matter", "-m", default="general", show_default=True,
              help="Client matter name (used to organize docs in the palace)")
@click.option("--config", "-c", default=None, help="Path to config.yaml")
def ingest(file: str, matter: str, config: str | None):
    """Ingest a PDF or DOCX file into the palace."""
    rag = _get_rag(config)
    with console.status(f"Ingesting [cyan]{file}[/cyan] into matter [yellow]{matter}[/yellow]…"):
        result = rag.ingest(file, matter=matter)

    console.print(
        f"[green]✓[/green] Stored [bold]{result['chunks_stored']}[/bold] chunks "
        f"from [cyan]{result['file']}[/cyan] into matter [yellow]{matter}[/yellow]"
    )


# ── ingest-dir ────────────────────────────────────────────────────────────────

@cli.command("ingest-dir")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--matter", "-m", default="general", show_default=True)
@click.option("--config", "-c", default=None)
def ingest_dir(directory: str, matter: str, config: str | None):
    """Ingest all PDF/DOCX files in a directory."""
    rag = _get_rag(config)
    dir_path = Path(directory)
    files = list(dir_path.glob("*.pdf")) + list(dir_path.glob("*.docx")) + list(dir_path.glob("*.txt"))

    if not files:
        console.print(f"[yellow]No PDF/DOCX/TXT files found in {directory}[/yellow]")
        return

    total_chunks = 0
    for f in files:
        with console.status(f"Ingesting {f.name}…"):
            try:
                result = rag.ingest(f, matter=matter)
                total_chunks += result["chunks_stored"]
                console.print(f"  [green]✓[/green] {f.name} — {result['chunks_stored']} chunks")
            except Exception as e:
                console.print(f"  [red]✗[/red] {f.name} — {e}")

    console.print(f"\n[bold green]Done.[/bold green] {len(files)} files, {total_chunks} total chunks stored.")


# ── clear ─────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--matter", "-m", default=None, help="Clear only this matter (omit to clear everything)")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt")
@click.option("--config", "-c", default=None)
def clear(matter: str | None, yes: bool, config: str | None):
    """Remove duplicate or unwanted chunks from the palace."""
    rag = _get_rag(config)
    if matter:
        msg = f"Delete all chunks for matter [yellow]{matter}[/yellow]?"
    else:
        msg = "[red]Delete ALL chunks from the palace?[/red] This cannot be undone."

    if not yes:
        click.confirm(msg, abort=True)

    deleted = rag.palace.clear_matter(matter) if matter else rag.palace.clear_all()

    console.print(f"[green]✓[/green] Deleted {deleted} chunks.")


# ── query ─────────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("question")
@click.option("--matter", "-m", default=None, help="Restrict search to this matter")
@click.option("--top-k", "-k", default=None, type=int, help="Number of chunks to retrieve")
@click.option("--stream/--no-stream", default=True, help="Stream the answer")
@click.option("--config", "-c", default=None)
def query(question: str, matter: str | None, top_k: int | None, stream: bool, config: str | None):
    """Ask a question about ingested documents."""
    rag = _get_rag(config)

    matter_label = f" [matter: {matter}]" if matter else ""
    console.print(f"\n[bold]Q:[/bold] {question}{matter_label}\n")
    console.print("[bold]A:[/bold] ", end="")

    if stream:
        try:
            for token in rag.stream_query(question, matter=matter, top_k=top_k):
                print(token, end="", flush=True)
            print()
        except Exception as e:
            console.print(f"\n[red]Error: {e}[/red]")
            sys.exit(1)
    else:
        with console.status("Thinking…"):
            result = rag.query(question, matter=matter, top_k=top_k)
        console.print(result["answer"])
        if result["sources"]:
            console.print("\n[dim]Sources:[/dim]")
            for s in result["sources"]:
                console.print(f"  [dim]• {s['filename']} — {s['section']} (score: {s['score']})[/dim]")


# ── summarise ─────────────────────────────────────────────────────────────────

@cli.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--config", "-c", default=None)
def summarise(file: str, config: str | None):
    """Generate a summary of a legal document (does not store it)."""
    rag = _get_rag(config)
    with console.status(f"Summarising [cyan]{file}[/cyan]…"):
        summary = rag.summarise(file)
    console.print(Panel(summary, title=f"Summary: {Path(file).name}", border_style="cyan"))


# ── status ────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--config", "-c", default=None)
def status(config: str | None):
    """Show palace status and LLM connectivity."""
    rag = _get_rag(config)
    with console.status("Checking status…"):
        info = rag.status()

    llm_status = "[green]✓ reachable[/green]" if info["llm_reachable"] else "[red]✗ unreachable[/red]"
    console.print(f"LLM backend:  [cyan]{info['llm_backend']}[/cyan] — {llm_status}")
    console.print(f"Palace path:  [dim]{info['palace_path']}[/dim]")
    console.print(f"Total chunks: [bold]{info['total_chunks']}[/bold]")

    if info["wings"]:
        table = Table(title="Matters in Palace")
        table.add_column("Matter (wing)", style="cyan")
        table.add_column("Topics (rooms)", style="yellow")
        for wing, rooms in info["wing_detail"].items():
            matter_name = wing.replace("wing_", "")
            room_list = ", ".join(rooms.keys())
            table.add_row(matter_name, room_list)
        console.print(table)
    else:
        console.print("[dim]No documents ingested yet.[/dim]")


# ── serve ─────────────────────────────────────────────────────────────────────

@cli.command()
@click.option("--host", default=None)
@click.option("--port", default=None, type=int)
@click.option("--config", "-c", default=None)
def serve(host: str | None, port: int | None, config: str | None):
    """Start the local web UI."""
    import os
    if config:
        os.environ["LEGAL_RAG_CONFIG"] = config

    from legal_rag.retrieval.retriever import LegalRAG
    cfg = LegalRAG(config).cfg
    web_cfg = cfg.get("web", {})
    _host = host or web_cfg.get("host", "127.0.0.1")
    _port = port or web_cfg.get("port", 8000)

    console.print(
        Panel.fit(
            f"[bold green]Web UI starting[/bold green]\n"
            f"Open: [link=http://{_host}:{_port}]http://{_host}:{_port}[/link]\n"
            f"[dim]Press Ctrl+C to stop[/dim]",
            title="Legal RAG Server",
        )
    )

    import uvicorn

    from legal_rag.web.app import create_app
    # Requests must name a loopback host, the bind address, or a name listed in
    # LEGAL_RAG_ALLOWED_HOSTS (guards against DNS rebinding).
    app = create_app(config_path=config, allowed_hosts=[_host])
    uvicorn.run(app, host=_host, port=_port, log_level="warning")


if __name__ == "__main__":
    cli()
