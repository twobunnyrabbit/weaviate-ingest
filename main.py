#!/usr/bin/env python3
"""
Weaviate Ingestion CLI

Main entry point for the Weaviate data ingestion pipeline.
Provides commands for analyzing, transforming, and importing joblib datasets.
"""

import logging
import sys
import warnings
from pathlib import Path
from typing import Optional

# Suppress protobuf warnings
warnings.filterwarnings("ignore", message=".*Protobuf gencode version.*")

import click
import weaviate
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from data_analyzer import analyze_joblib_file, DatasetAnalysis
from data_transformer import transform_joblib_data, DataTransformer
from collection_manager import (
    CollectionManager, 
    create_collection_from_analysis,
    WeaviateDataTypeMapper
)
from batch_importer import (
    BatchImporter, 
    BatchConfig, 
    BatchStrategy,
    import_objects_to_collection
)

console = Console()


def setup_logging(verbose: bool = False) -> None:
    """Configure logging with rich formatting."""
    level = logging.DEBUG if verbose else logging.INFO
    
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)]
    )


@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
@click.option('--weaviate-url', default='http://localhost:8080', 
              help='Weaviate server URL')
@click.pass_context
def cli(ctx: click.Context, verbose: bool, weaviate_url: str) -> None:
    """Weaviate data ingestion pipeline for joblib datasets."""
    setup_logging(verbose)
    
    # Store context for subcommands
    ctx.ensure_object(dict)
    ctx.obj['verbose'] = verbose
    ctx.obj['weaviate_url'] = weaviate_url


@cli.command()
@click.argument('file_path', type=click.Path(exists=True, path_type=Path))
@click.option('--output', '-o', type=click.Path(path_type=Path), 
              help='Save analysis results to JSON file')
def analyze(file_path: Path, output: Optional[Path]) -> None:
    """Analyze a joblib file and display schema information."""
    console.print(f"[bold blue]Analyzing:[/bold blue] {file_path}")
    
    try:
        analysis = analyze_joblib_file(file_path)
        
        # Display results
        console.print(f"\n[bold green]Analysis Complete![/bold green]")
        console.print(f"Total Records: {analysis.total_records:,}")
        console.print(f"Properties: {len(analysis.properties)}")
        console.print(f"Vectorizable Fields: {len(analysis.vectorizable_fields)}")
        console.print(f"Suggested Collection: {analysis.suggested_collection_name}")
        
        # Show property details
        table = Table(title="Property Analysis")
        table.add_column("Property", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Vectorize", style="green")
        table.add_column("Null %", style="yellow")
        table.add_column("Unique", style="blue")
        
        for name, prop in analysis.properties.items():
            null_pct = f"{(prop.null_count / prop.total_count) * 100:.1f}%"
            vectorize = "✓" if prop.should_vectorize else "✗"
            
            table.add_row(
                name,
                prop.weaviate_type,
                vectorize,
                null_pct,
                str(prop.unique_count)
            )
        
        console.print(table)
        
        # Show issues if any
        if analysis.issues:
            console.print("\n[bold red]Issues Found:[/bold red]")
            for issue in analysis.issues:
                console.print(f"  • {issue}")
        
        # Save to file if requested
        if output:
            import json
            analysis_data = {
                'file_path': str(analysis.file_path),
                'total_records': analysis.total_records,
                'properties': {
                    name: {
                        'weaviate_type': prop.weaviate_type,
                        'should_vectorize': prop.should_vectorize,
                        'null_count': prop.null_count,
                        'unique_count': prop.unique_count,
                        'description': prop.description
                    }
                    for name, prop in analysis.properties.items()
                },
                'vectorizable_fields': analysis.vectorizable_fields,
                'suggested_collection_name': analysis.suggested_collection_name,
                'issues': analysis.issues
            }
            
            output.write_text(json.dumps(analysis_data, indent=2))
            console.print(f"\n[dim]Analysis saved to: {output}[/dim]")
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.argument('file_path', type=click.Path(exists=True, path_type=Path))
@click.option('--collection-name', '-c', help='Name for the collection')
@click.option('--vectorizer', default='text2vec-transformers',
              help='Vectorizer to use')
@click.option('--overwrite', is_flag=True, 
              help='Overwrite existing collection')
@click.pass_context
def create_collection(ctx: click.Context, file_path: Path, 
                     collection_name: Optional[str], vectorizer: str,
                     overwrite: bool) -> None:
    """Create a Weaviate collection from joblib file analysis."""
    console.print(f"[bold blue]Creating collection from:[/bold blue] {file_path}")
    
    try:
        # Analyze the file
        analysis = analyze_joblib_file(file_path)
        collection_name = collection_name or analysis.suggested_collection_name
        
        # Connect to Weaviate
        client = weaviate.connect_to_local()
        
        try:
            manager = CollectionManager(client)
            
            # Check if collection exists
            if manager.collection_exists(collection_name):
                if overwrite:
                    console.print(f"[yellow]Deleting existing collection:[/yellow] {collection_name}")
                    manager.delete_collection(collection_name)
                else:
                    console.print(f"[red]Collection '{collection_name}' already exists. Use --overwrite to replace.[/red]")
                    sys.exit(1)
            
            # Create collection
            created_name = create_collection_from_analysis(
                client, analysis, collection_name, vectorizer
            )
            
            if created_name:
                console.print(f"[bold green]✓ Collection created:[/bold green] {created_name}")
                
                # Show collection stats
                stats = manager.get_collection_stats(created_name)
                console.print(f"Properties: {stats.get('properties', 0)}")
                console.print(f"Vectorizer: {stats.get('vectorizer', 'N/A')}")
            else:
                console.print("[bold red]Failed to create collection[/bold red]")
                sys.exit(1)
                
        finally:
            client.close()
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.argument('file_path', type=click.Path(exists=True, path_type=Path))
@click.argument('collection_name')
@click.option('--batch-size', default=100, help='Batch size for import')
@click.option('--strategy', type=click.Choice(['dynamic', 'fixed_size', 'rate_limited']),
              default='dynamic', help='Batching strategy')
@click.option('--requests-per-minute', type=int, 
              help='Rate limit for rate_limited strategy')
@click.option('--workers', default=1, help='Number of worker threads')
@click.option('--retries', default=3, help='Number of retry attempts')
@click.option('--create-collection', is_flag=True,
              help='Auto-create collection if it does not exist')
@click.pass_context
def import_data(ctx: click.Context, file_path: Path, collection_name: str,
               batch_size: int, strategy: str, requests_per_minute: Optional[int],
               workers: int, retries: int, create_collection: bool) -> None:
    """Import joblib data into a Weaviate collection."""
    console.print(f"[bold blue]Importing:[/bold blue] {file_path} → {collection_name}")
    
    try:
        # Analyze and transform data
        console.print("Analyzing data structure...")
        analysis = analyze_joblib_file(file_path)
        
        # Load raw data
        import joblib
        console.print("Loading data...")
        raw_data = joblib.load(file_path)
        
        # Convert to records
        if hasattr(raw_data, 'to_dict'):  # DataFrame
            records = raw_data.to_dict('records')
        elif isinstance(raw_data, list):
            records = raw_data
        else:
            records = [raw_data]
        
        console.print(f"Transforming {len(records):,} records...")
        transformed_objects, transform_stats = transform_joblib_data(analysis, records)
        
        console.print(f"Successfully transformed: {transform_stats.successful_transforms:,} objects")
        if transform_stats.failed_transforms > 0:
            console.print(f"[yellow]Failed transforms: {transform_stats.failed_transforms}[/yellow]")
        
        # Connect to Weaviate
        client = weaviate.connect_to_local()
        
        try:
            manager = CollectionManager(client)
            
            # Create collection if requested and doesn't exist
            if create_collection and not manager.collection_exists(collection_name):
                console.print(f"Creating collection: {collection_name}")
                created_name = create_collection_from_analysis(client, analysis, collection_name)
                if not created_name:
                    console.print("[red]Failed to create collection[/red]")
                    sys.exit(1)
            
            # Configure batch import
            batch_strategy = BatchStrategy(strategy)
            config = BatchConfig(
                strategy=batch_strategy,
                batch_size=batch_size,
                num_workers=workers,
                connection_error_retries=retries,
                timeout_retries=retries,
                requests_per_minute=requests_per_minute
            )
            
            # Import data
            console.print(f"Starting import with {strategy} batching...")
            import_stats = import_objects_to_collection(
                client, collection_name, transformed_objects, config
            )
            
            # Display results
            console.print("\n[bold green]Import Complete![/bold green]")
            
            results_table = Table(title="Import Results")
            results_table.add_column("Metric", style="cyan")
            results_table.add_column("Value", style="magenta")
            
            results_table.add_row("Total Objects", f"{import_stats.total_objects:,}")
            results_table.add_row("Successful", f"{import_stats.successful_imports:,}")
            results_table.add_row("Failed", f"{import_stats.failed_imports:,}")
            results_table.add_row("Success Rate", f"{import_stats.success_rate:.2%}")
            results_table.add_row("Duration", f"{import_stats.duration:.2f}s")
            results_table.add_row("Throughput", f"{import_stats.throughput:.1f} obj/sec")
            
            console.print(results_table)
            
            if import_stats.errors:
                console.print(f"\n[yellow]First 5 errors:[/yellow]")
                for error in import_stats.errors[:5]:
                    console.print(f"  • {error}")
                    
        finally:
            client.close()
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.argument('collection_name')
@click.option('--confirm', is_flag=True, help='Skip confirmation prompt')
@click.pass_context
def delete_collection(ctx: click.Context, collection_name: str, confirm: bool) -> None:
    """Delete a Weaviate collection."""
    try:
        client = weaviate.connect_to_local()
        
        try:
            manager = CollectionManager(client)
            
            # Check if collection exists
            if not manager.collection_exists(collection_name):
                console.print(f"[red]Collection '{collection_name}' does not exist[/red]")
                return
            
            # Get collection stats before deletion
            stats = manager.get_collection_stats(collection_name)
            object_count = stats.get('object_count', 0)
            
            # Confirmation prompt
            if not confirm:
                console.print(f"[yellow]Are you sure you want to delete collection '{collection_name}'?[/yellow]")
                console.print(f"This collection contains {object_count:,} objects and will be permanently deleted.")
                
                import click
                if not click.confirm("Continue?"):
                    console.print("Deletion cancelled.")
                    return
            
            # Delete the collection
            success = manager.delete_collection(collection_name)
            
            if success:
                console.print(f"[bold green]✓ Successfully deleted collection:[/bold green] {collection_name}")
                console.print(f"Removed {object_count:,} objects")
            else:
                console.print(f"[bold red]Failed to delete collection:[/bold red] {collection_name}")
                
        finally:
            client.close()
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.pass_context
def collections(ctx: click.Context) -> None:
    """List all collections in Weaviate."""
    try:
        client = weaviate.connect_to_local()
        
        try:
            manager = CollectionManager(client)
            collection_names = manager.list_collections()
            
            if not collection_names:
                console.print("[dim]No collections found[/dim]")
                return
            
            table = Table(title="Weaviate Collections")
            table.add_column("Name", style="cyan")
            table.add_column("Objects", style="magenta")
            table.add_column("Properties", style="green")
            table.add_column("Vectorizer", style="yellow")
            
            for name in collection_names:
                stats = manager.get_collection_stats(name)
                table.add_row(
                    name,
                    f"{stats.get('object_count', 0):,}",
                    str(stats.get('properties', 0)),
                    stats.get('vectorizer', 'N/A')
                )
            
            console.print(table)
            
        finally:
            client.close()
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


@cli.command()
@click.argument('file_path', type=click.Path(exists=True, path_type=Path))
@click.option('--collection-name', '-c', help='Collection name (auto-generated if not provided)')
@click.option('--batch-size', default=100, help='Batch size for import')
@click.option('--vectorizer', default='text2vec-transformers', help='Vectorizer to use')
@click.pass_context
def pipeline(ctx: click.Context, file_path: Path, collection_name: Optional[str],
            batch_size: int, vectorizer: str) -> None:
    """Run the complete ingestion pipeline: analyze → create collection → import."""
    console.print(f"[bold blue]Running complete pipeline for:[/bold blue] {file_path}")
    
    try:
        # Step 1: Analyze
        console.print("\n[bold]Step 1: Analyzing data...[/bold]")
        analysis = analyze_joblib_file(file_path)
        collection_name = collection_name or analysis.suggested_collection_name
        
        console.print(f"✓ Found {analysis.total_records:,} records")
        console.print(f"✓ Identified {len(analysis.properties)} properties")
        console.print(f"✓ Collection name: {collection_name}")
        
        # Step 2: Transform data
        console.print("\n[bold]Step 2: Transforming data...[/bold]")
        import joblib
        raw_data = joblib.load(file_path)
        
        if hasattr(raw_data, 'to_dict'):
            records = raw_data.to_dict('records')
        elif isinstance(raw_data, list):
            records = raw_data
        else:
            records = [raw_data]
        
        transformed_objects, transform_stats = transform_joblib_data(analysis, records)
        console.print(f"✓ Transformed {transform_stats.successful_transforms:,} objects")
        
        # Step 3: Connect and create collection
        console.print("\n[bold]Step 3: Creating collection...[/bold]")
        client = weaviate.connect_to_local()
        
        try:
            manager = CollectionManager(client)
            
            # Delete existing collection if it exists
            if manager.collection_exists(collection_name):
                console.print(f"⚠ Deleting existing collection: {collection_name}")
                manager.delete_collection(collection_name)
            
            created_name = create_collection_from_analysis(
                client, analysis, collection_name, vectorizer
            )
            
            if not created_name:
                console.print("[red]Failed to create collection[/red]")
                sys.exit(1)
            
            console.print(f"✓ Created collection: {created_name}")
            
            # Step 4: Import data
            console.print("\n[bold]Step 4: Importing data...[/bold]")
            config = BatchConfig(
                strategy=BatchStrategy.DYNAMIC,
                batch_size=batch_size,
                connection_error_retries=3
            )
            
            import_stats = import_objects_to_collection(
                client, created_name, transformed_objects, config
            )
            
            # Final results
            console.print("\n[bold green]🎉 Pipeline Complete![/bold green]")
            console.print(f"Collection: {created_name}")
            console.print(f"Objects imported: {import_stats.successful_imports:,}/{import_stats.total_objects:,}")
            console.print(f"Success rate: {import_stats.success_rate:.2%}")
            console.print(f"Duration: {import_stats.duration:.2f}s")
            
        finally:
            client.close()
            
    except Exception as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        sys.exit(1)


def main() -> None:
    """Main entry point."""
    cli()


if __name__ == "__main__":
    main()
