"""
Optimized batch import engine for Weaviate.

This module provides functionality to:
- Efficiently import large datasets using Weaviate's dynamic batching
- Handle errors and retries with exponential backoff
- Monitor import progress and performance
- Support various batching strategies (dynamic, fixed-size, rate-limited)
"""

import logging
import time
from typing import Any, Dict, List, Optional, Callable, Generator, Tuple
from dataclasses import dataclass, field
from enum import Enum
import weaviate
from weaviate.classes.data import DataObject
from data_transformer import TransformedObject
from rich.progress import Progress, TaskID, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.console import Console
import threading
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor, as_completed
import traceback

logger = logging.getLogger(__name__)
console = Console()


class BatchStrategy(Enum):
    """Available batching strategies."""
    DYNAMIC = "dynamic"
    FIXED_SIZE = "fixed_size"
    RATE_LIMITED = "rate_limited"


@dataclass
class BatchConfig:
    """Configuration for batch import operations."""
    strategy: BatchStrategy = BatchStrategy.DYNAMIC
    batch_size: int = 100
    num_workers: int = 1
    connection_error_retries: int = 3
    timeout_retries: int = 2
    requests_per_minute: Optional[int] = None
    max_retry_delay: float = 60.0
    progress_callback: Optional[Callable[[int, int], None]] = None
    
    # Dynamic batching specific
    dynamic_factor: float = 1.0
    
    # Fixed size batching specific
    concurrent_requests: int = 10


@dataclass 
class ImportStats:
    """Statistics from batch import operations."""
    total_objects: int = 0
    successful_imports: int = 0
    failed_imports: int = 0
    retried_objects: int = 0
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    errors: List[str] = field(default_factory=list)
    
    @property
    def duration(self) -> float:
        """Get import duration in seconds."""
        end = self.end_time or time.time()
        return end - self.start_time
    
    @property
    def success_rate(self) -> float:
        """Calculate import success rate."""
        if self.total_objects == 0:
            return 0.0
        return self.successful_imports / self.total_objects
    
    @property
    def throughput(self) -> float:
        """Calculate objects per second throughput."""
        duration = self.duration
        if duration == 0:
            return 0.0
        return self.successful_imports / duration


class ErrorHandler:
    """Handles errors and retries for batch operations."""
    
    def __init__(self, config: BatchConfig):
        """
        Initialize error handler.
        
        Args:
            config: Batch configuration
        """
        self.config = config
        self.retry_counts = {}
    
    def should_retry(self, error: Exception, object_id: str) -> bool:
        """
        Determine if an error should be retried.
        
        Args:
            error: Exception that occurred
            object_id: ID of the object that failed
            
        Returns:
            True if should retry, False otherwise
        """
        # Check retry count
        current_retries = self.retry_counts.get(object_id, 0)
        
        # Determine max retries based on error type
        if "ConnectionError" in str(type(error)):
            max_retries = self.config.connection_error_retries
        elif "TimeoutError" in str(type(error)) or "timeout" in str(error).lower():
            max_retries = self.config.timeout_retries
        else:
            max_retries = 1  # Other errors get one retry
        
        if current_retries >= max_retries:
            return False
        
        # Check if error is retryable
        retryable_errors = [
            "ConnectionError",
            "TimeoutError", 
            "503",  # Service Unavailable
            "502",  # Bad Gateway
            "500",  # Internal Server Error
            "429",  # Too Many Requests
        ]
        
        return any(retryable in str(error) for retryable in retryable_errors)
    
    def record_retry(self, object_id: str) -> float:
        """
        Record a retry attempt and return delay.
        
        Args:
            object_id: ID of the object being retried
            
        Returns:
            Delay in seconds before retry
        """
        self.retry_counts[object_id] = self.retry_counts.get(object_id, 0) + 1
        retry_count = self.retry_counts[object_id]
        
        # Exponential backoff with jitter
        import random
        base_delay = min(2 ** retry_count, self.config.max_retry_delay)
        jitter = random.uniform(0.1, 0.9)
        
        return base_delay * jitter


class ProgressTracker:
    """Tracks and displays import progress."""
    
    def __init__(self, total_objects: int, show_progress: bool = True):
        """
        Initialize progress tracker.
        
        Args:
            total_objects: Total number of objects to import
            show_progress: Whether to show progress bar
        """
        self.total_objects = total_objects
        self.show_progress = show_progress
        self.processed = 0
        self.successful = 0
        self.failed = 0
        
        if show_progress:
            self.progress = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeRemainingColumn(),
                console=console
            )
            self.task_id = None
        else:
            self.progress = None
    
    def start(self):
        """Start progress tracking."""
        if self.progress:
            self.progress.start()
            self.task_id = self.progress.add_task(
                "Importing objects...", 
                total=self.total_objects
            )
    
    def update(self, processed: int, successful: int, failed: int):
        """Update progress."""
        self.processed = processed
        self.successful = successful
        self.failed = failed
        
        if self.progress and self.task_id:
            self.progress.update(
                self.task_id,
                completed=processed,
                description=f"Importing objects... ({successful} success, {failed} failed)"
            )
    
    def finish(self):
        """Finish progress tracking."""
        if self.progress:
            self.progress.stop()


class BatchImporter:
    """Main batch import engine."""
    
    def __init__(self, client: weaviate.WeaviateClient, config: Optional[BatchConfig] = None):
        """
        Initialize batch importer.
        
        Args:
            client: Connected Weaviate client
            config: Batch configuration (uses defaults if None)
        """
        self.client = client
        self.config = config or BatchConfig()
        self.error_handler = ErrorHandler(self.config)
        
    def import_objects(
        self, 
        collection_name: str,
        objects: List[TransformedObject],
        show_progress: bool = True
    ) -> ImportStats:
        """
        Import objects into a Weaviate collection.
        
        Args:
            collection_name: Name of the target collection
            objects: List of transformed objects to import
            show_progress: Whether to show progress bar
            
        Returns:
            Import statistics
        """
        stats = ImportStats(total_objects=len(objects))
        
        if not objects:
            logger.warning("No objects to import")
            return stats
        
        logger.info(f"Starting import of {len(objects)} objects to collection '{collection_name}'")
        
        # Initialize progress tracker
        progress_tracker = ProgressTracker(len(objects), show_progress)
        progress_tracker.start()
        
        try:
            # Get collection reference
            collection = self.client.collections.get(collection_name)
            
            # Choose batching strategy
            if self.config.strategy == BatchStrategy.DYNAMIC:
                self._import_dynamic_batching(collection, objects, stats, progress_tracker)
            elif self.config.strategy == BatchStrategy.FIXED_SIZE:
                self._import_fixed_size_batching(collection, objects, stats, progress_tracker)
            elif self.config.strategy == BatchStrategy.RATE_LIMITED:
                self._import_rate_limited_batching(collection, objects, stats, progress_tracker)
            
            stats.end_time = time.time()
            
            logger.info(f"Import completed: {stats.successful_imports}/{stats.total_objects} objects "
                       f"({stats.success_rate:.2%} success rate) in {stats.duration:.2f}s "
                       f"({stats.throughput:.1f} objects/sec)")
            
        except Exception as e:
            logger.error(f"Import failed: {e}")
            stats.errors.append(str(e))
            stats.end_time = time.time()
        
        finally:
            progress_tracker.finish()
        
        return stats
    
    def _import_dynamic_batching(
        self,
        collection: Any,
        objects: List[TransformedObject], 
        stats: ImportStats,
        progress_tracker: ProgressTracker
    ):
        """Import using dynamic batching strategy."""
        logger.info("Using dynamic batching strategy")
        
        # Convert to DataObjects
        data_objects = [self._to_data_object(obj) for obj in objects]
        
        # Use context manager for batch operations
        with self.client.batch.dynamic() as batch:
            batch.timeout_retries = self.config.timeout_retries
            batch.connection_error_retries = self.config.connection_error_retries
            
            for i, data_obj in enumerate(data_objects):
                try:
                    # Add object to batch - use the batch context manager
                    batch.add_object(
                        collection=collection.name,
                        properties=data_obj.properties,
                        uuid=data_obj.uuid,
                        vector=data_obj.vector
                    )
                    stats.successful_imports += 1
                    
                except Exception as e:
                    logger.error(f"Failed to add object {i}: {e}")
                    stats.failed_imports += 1
                    stats.errors.append(f"Object {i}: {str(e)}")
                
                # Update progress
                processed = i + 1
                progress_tracker.update(processed, stats.successful_imports, stats.failed_imports)
                
                # Call progress callback if provided
                if self.config.progress_callback:
                    self.config.progress_callback(processed, len(objects))
    
    def _import_fixed_size_batching(
        self,
        collection: Any,
        objects: List[TransformedObject],
        stats: ImportStats, 
        progress_tracker: ProgressTracker
    ):
        """Import using fixed-size batching strategy."""
        logger.info(f"Using fixed-size batching: {self.config.batch_size} objects per batch")
        
        # Process in chunks
        for i in range(0, len(objects), self.config.batch_size):
            batch_objects = objects[i:i + self.config.batch_size]
            data_objects = [self._to_data_object(obj) for obj in batch_objects]
            
            # Import batch with retries
            batch_stats = self._import_batch_with_retries(collection, data_objects, i)
            
            # Update stats
            stats.successful_imports += batch_stats['successful']
            stats.failed_imports += batch_stats['failed']
            stats.retried_objects += batch_stats['retried']
            stats.errors.extend(batch_stats['errors'])
            
            # Update progress
            processed = min(i + self.config.batch_size, len(objects))
            progress_tracker.update(processed, stats.successful_imports, stats.failed_imports)
            
            # Call progress callback
            if self.config.progress_callback:
                self.config.progress_callback(processed, len(objects))
    
    def _import_rate_limited_batching(
        self,
        collection: Any,
        objects: List[TransformedObject],
        stats: ImportStats,
        progress_tracker: ProgressTracker
    ):
        """Import using rate-limited batching strategy."""
        if not self.config.requests_per_minute:
            raise ValueError("requests_per_minute must be set for rate-limited batching")
        
        logger.info(f"Using rate-limited batching: {self.config.requests_per_minute} requests/minute")
        
        # Calculate delay between requests
        delay_between_requests = 60.0 / self.config.requests_per_minute
        
        # Process objects with rate limiting
        for i, obj in enumerate(objects):
            data_obj = self._to_data_object(obj)
            
            try:
                # Import single object
                collection.data.insert(data_obj)
                stats.successful_imports += 1
                
            except Exception as e:
                logger.error(f"Failed to import object {i}: {e}")
                stats.failed_imports += 1
                stats.errors.append(f"Object {i}: {str(e)}")
            
            # Update progress
            processed = i + 1
            progress_tracker.update(processed, stats.successful_imports, stats.failed_imports)
            
            # Rate limiting delay
            if i < len(objects) - 1:  # Don't delay after last object
                time.sleep(delay_between_requests)
            
            # Call progress callback
            if self.config.progress_callback:
                self.config.progress_callback(processed, len(objects))
    
    def _import_batch_with_retries(
        self,
        collection: Any,
        data_objects: List[DataObject],
        batch_start_index: int
    ) -> Dict[str, Any]:
        """Import a batch with retry logic."""
        batch_stats = {
            'successful': 0,
            'failed': 0,
            'retried': 0,
            'errors': []
        }
        
        retry_queue = list(enumerate(data_objects))
        
        while retry_queue:
            current_batch = retry_queue.copy()
            retry_queue.clear()
            
            try:
                # Attempt batch import
                objects_to_import = [obj for _, obj in current_batch]
                response = collection.data.insert_many(objects_to_import)
                
                # Process results
                for (local_idx, data_obj), result in zip(current_batch, response):
                    object_id = f"batch_{batch_start_index}_{local_idx}"
                    
                    if hasattr(result, 'errors') and result.errors:
                        # Object failed
                        error_msg = str(result.errors)
                        
                        if self.error_handler.should_retry(Exception(error_msg), object_id):
                            # Retry this object
                            retry_delay = self.error_handler.record_retry(object_id)
                            time.sleep(retry_delay)
                            retry_queue.append((local_idx, data_obj))
                            batch_stats['retried'] += 1
                        else:
                            # Give up on this object
                            batch_stats['failed'] += 1
                            batch_stats['errors'].append(f"Object {object_id}: {error_msg}")
                    else:
                        # Object succeeded
                        batch_stats['successful'] += 1
                        
            except Exception as e:
                # Entire batch failed
                logger.error(f"Batch import failed: {e}")
                
                # Decide whether to retry individual objects
                for local_idx, data_obj in current_batch:
                    object_id = f"batch_{batch_start_index}_{local_idx}"
                    
                    if self.error_handler.should_retry(e, object_id):
                        retry_delay = self.error_handler.record_retry(object_id)
                        time.sleep(retry_delay)
                        retry_queue.append((local_idx, data_obj))
                        batch_stats['retried'] += 1
                    else:
                        batch_stats['failed'] += 1
                        batch_stats['errors'].append(f"Object {object_id}: {str(e)}")
        
        return batch_stats
    
    def _to_data_object(self, transformed_obj: TransformedObject) -> DataObject:
        """Convert TransformedObject to Weaviate DataObject."""
        return DataObject(
            properties=transformed_obj.properties,
            uuid=transformed_obj.uuid,
            vector=transformed_obj.vector
        )


def import_objects_to_collection(
    client: weaviate.WeaviateClient,
    collection_name: str,
    objects: List[TransformedObject],
    config: Optional[BatchConfig] = None,
    show_progress: bool = True
) -> ImportStats:
    """
    Convenience function to import objects to a collection.
    
    Args:
        client: Connected Weaviate client
        collection_name: Target collection name
        objects: List of transformed objects
        config: Batch configuration
        show_progress: Whether to show progress bar
        
    Returns:
        Import statistics
    """
    importer = BatchImporter(client, config)
    return importer.import_objects(collection_name, objects, show_progress)


if __name__ == "__main__":
    # Example usage
    import sys
    import joblib
    from data_analyzer import analyze_joblib_file
    from data_transformer import transform_joblib_data
    from collection_manager import create_collection_from_analysis
    
    if len(sys.argv) < 2:
        print("Usage: python batch_importer.py <joblib_file> [collection_name]")
        sys.exit(1)
    
    # Analyze and transform data
    file_path = sys.argv[1]
    collection_name = sys.argv[2] if len(sys.argv) > 2 else None
    
    print("Analyzing data...")
    analysis = analyze_joblib_file(file_path)
    
    # Load and transform data
    raw_data = joblib.load(file_path)
    if hasattr(raw_data, 'to_dict'):  # DataFrame
        records = raw_data.to_dict('records')
    elif isinstance(raw_data, list):
        records = raw_data
    else:
        records = [raw_data]
    
    print("Transforming data...")
    transformed_objects, transform_stats = transform_joblib_data(analysis, records)
    
    print(f"Transformation complete: {transform_stats.successful_transforms} objects")
    
    # Connect to Weaviate
    client = weaviate.connect_to_local()
    
    try:
        # Create collection if needed
        if not collection_name:
            collection_name = create_collection_from_analysis(client, analysis)
            if not collection_name:
                print("Failed to create collection")
                sys.exit(1)
        
        print(f"Importing to collection: {collection_name}")
        
        # Configure batch import
        config = BatchConfig(
            strategy=BatchStrategy.DYNAMIC,
            batch_size=100,
            connection_error_retries=3
        )
        
        # Import objects
        import_stats = import_objects_to_collection(
            client, collection_name, transformed_objects, config
        )
        
        # Print results
        print(f"\nImport Results:")
        print(f"Success Rate: {import_stats.success_rate:.2%}")
        print(f"Duration: {import_stats.duration:.2f}s")
        print(f"Throughput: {import_stats.throughput:.1f} objects/sec")
        
        if import_stats.errors:
            print(f"\nFirst 5 errors:")
            for error in import_stats.errors[:5]:
                print(f"  - {error}")
                
    finally:
        client.close()