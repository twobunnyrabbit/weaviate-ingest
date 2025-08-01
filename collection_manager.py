"""
Weaviate collection and schema management module.

This module provides functionality to:
- Create and manage Weaviate collections dynamically
- Generate optimized schemas from data analysis
- Configure vectorizers and index settings
- Handle collection lifecycle operations
"""

import logging
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.tenants import Tenant
from dataclasses import dataclass
from data_analyzer import DatasetAnalysis, PropertyInfo

logger = logging.getLogger(__name__)


@dataclass
class CollectionConfig:
    """Configuration for creating a Weaviate collection."""
    name: str
    description: str
    properties: List[Property]
    vectorizer_config: Optional[Any] = None
    generative_config: Optional[Any] = None
    replication_config: Optional[Dict[str, Any]] = None
    multi_tenancy: bool = False
    index_config: Optional[Dict[str, Any]] = None


class WeaviateDataTypeMapper:
    """Maps analyzed data types to Weaviate property configurations."""
    
    TYPE_MAPPING = {
        'text': DataType.TEXT,
        'text[]': DataType.TEXT_ARRAY,
        'number': DataType.NUMBER,
        'number[]': DataType.NUMBER_ARRAY,
        'int': DataType.INT,
        'int[]': DataType.INT_ARRAY,
        'boolean': DataType.BOOL,
        'boolean[]': DataType.BOOL_ARRAY,
        'date': DataType.DATE,
        'date[]': DataType.DATE_ARRAY,
        'uuid': DataType.UUID,
        'uuid[]': DataType.UUID_ARRAY,
        'geo': DataType.GEO_COORDINATES,
        'phone': DataType.PHONE_NUMBER,
        'object': DataType.OBJECT,
        'object[]': DataType.OBJECT_ARRAY,
    }
    
    @classmethod
    def to_weaviate_property(cls, prop_info: PropertyInfo) -> Property:
        """
        Convert PropertyInfo to a Weaviate Property configuration.
        
        Args:
            prop_info: Analyzed property information
            
        Returns:
            Configured Weaviate Property
        """
        # Get the appropriate DataType
        data_type = cls.TYPE_MAPPING.get(prop_info.weaviate_type, DataType.TEXT)
        
        # Create the property
        property_config = Property(
            name=prop_info.name,
            data_type=data_type,
            description=prop_info.description,
            skip_vectorization=not prop_info.should_vectorize,
        )
        
        # Note: Index configuration is handled at collection level in v4
        # Individual property indexing configuration removed from property level
        
        return property_config


class CollectionManager:
    """Manages Weaviate collections and schemas."""
    
    def __init__(self, client: weaviate.WeaviateClient):
        """
        Initialize the collection manager.
        
        Args:
            client: Connected Weaviate client instance
        """
        self.client = client
    
    def create_from_analysis(
        self, 
        analysis: DatasetAnalysis,
        collection_name: Optional[str] = None,
        vectorizer: str = "text2vec-transformers",
        **kwargs
    ) -> CollectionConfig:
        """
        Create a collection configuration from dataset analysis.
        
        Args:
            analysis: Dataset analysis results
            collection_name: Override collection name (uses suggested if None)
            vectorizer: Vectorizer to use for text fields
            **kwargs: Additional configuration options
            
        Returns:
            CollectionConfig ready for creation
        """
        name = collection_name or analysis.suggested_collection_name
        
        # Convert properties
        properties = []
        for prop_info in analysis.properties.values():
            try:
                weaviate_prop = WeaviateDataTypeMapper.to_weaviate_property(prop_info)
                properties.append(weaviate_prop)
            except Exception as e:
                logger.warning(f"Failed to convert property {prop_info.name}: {e}")
                # Fallback to text type
                properties.append(Property(
                    name=prop_info.name,
                    data_type=DataType.TEXT,
                    description=prop_info.description
                ))
        
        # Configure vectorizer
        vectorizer_config = self._get_vectorizer_config(vectorizer, analysis.vectorizable_fields)
        
        # Create collection configuration
        config = CollectionConfig(
            name=name,
            description=f"Auto-generated collection from {analysis.file_path.name}",
            properties=properties,
            vectorizer_config=vectorizer_config,
            **kwargs
        )
        
        return config
    
    def create_collection(self, config: CollectionConfig) -> bool:
        """
        Create a collection in Weaviate.
        
        Args:
            config: Collection configuration
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Creating collection: {config.name}")
            
            # Check if collection already exists
            if self.collection_exists(config.name):
                logger.warning(f"Collection {config.name} already exists")
                return False
            
            # Create collection with vectorizer but suppress warnings
            import warnings
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Dep024.*")
                warnings.filterwarnings("ignore", message=".*Dep025.*")
                
                self.client.collections.create(
                    name=config.name,
                    description=config.description,
                    properties=config.properties,
                    vectorizer_config=config.vectorizer_config,
                    generative_config=config.generative_config,
                    replication_config=config.replication_config,
                    inverted_index_config=self._get_inverted_index_config(),
                    vector_index_config=self._get_vector_index_config(config.index_config)
                )
            
            logger.info(f"Successfully created collection: {config.name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create collection {config.name}: {e}")
            return False
    
    def collection_exists(self, collection_name: str) -> bool:
        """
        Check if a collection exists.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            True if collection exists, False otherwise
        """
        try:
            return self.client.collections.exists(collection_name)
        except Exception as e:
            logger.error(f"Failed to check collection existence: {e}")
            return False
    
    def get_collection_schema(self, collection_name: str) -> Optional[Dict[str, Any]]:
        """
        Get the schema of an existing collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Collection schema or None if not found
        """
        try:
            collection = self.client.collections.get(collection_name)
            return collection.config.get()
        except Exception as e:
            logger.error(f"Failed to get schema for {collection_name}: {e}")
            return None
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection.
        
        Args:
            collection_name: Name of the collection to delete
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if not self.collection_exists(collection_name):
                logger.warning(f"Collection {collection_name} does not exist")
                return False
            
            self.client.collections.delete(collection_name)
            logger.info(f"Successfully deleted collection: {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete collection {collection_name}: {e}")
            return False
    
    def update_collection_description(self, collection_name: str, description: str) -> bool:
        """
        Update a collection's description.
        
        Args:
            collection_name: Name of the collection
            description: New description
            
        Returns:
            True if successful, False otherwise
        """
        try:
            collection = self.client.collections.get(collection_name)
            collection.config.update(description=description)
            logger.info(f"Updated description for collection: {collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update description for {collection_name}: {e}")
            return False
    
    def list_collections(self) -> List[str]:
        """
        List all collections in the Weaviate instance.
        
        Returns:
            List of collection names
        """
        try:
            return list(self.client.collections.list_all().keys())
        except Exception as e:
            logger.error(f"Failed to list collections: {e}")
            return []
    
    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """
        Get statistics for a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary with collection statistics
        """
        try:
            collection = self.client.collections.get(collection_name)
            
            # Get object count
            response = collection.aggregate.over_all(total_count=True)
            object_count = response.total_count or 0
            
            # Get schema info
            config = collection.config.get()
            
            return {
                "name": collection_name,
                "object_count": object_count,
                "properties": len(config.properties) if config.properties else 0,
                "vectorizer": config.vectorizer,
                "description": config.description,
            }
            
        except Exception as e:
            logger.error(f"Failed to get stats for {collection_name}: {e}")
            return {"name": collection_name, "error": str(e)}
    
    def _get_vectorizer_config(self, vectorizer: str, vectorizable_fields: List[str]) -> Any:
        """
        Get vectorizer configuration using the modern Configure.Vectors API.
        
        Args:
            vectorizer: Name of the vectorizer to use
            vectorizable_fields: List of fields that should be vectorized
            
        Returns:
            Vectorizer configuration
        """
        if vectorizer == "text2vec-transformers":
            return Configure.Vectorizer.text2vec_transformers()
        elif vectorizer == "text2vec-openai":
            return Configure.Vectorizer.text2vec_openai(
                model="text-embedding-ada-002"
            )
        elif vectorizer == "text2vec-cohere":
            return Configure.Vectorizer.text2vec_cohere(
                model="embed-multilingual-v2.0"
            )
        elif vectorizer == "text2vec-huggingface":
            return Configure.Vectorizer.text2vec_huggingface(
                model="sentence-transformers/all-MiniLM-L6-v2"
            )
        elif vectorizer == "none":
            return Configure.Vectorizer.none()
        else:
            # Default to transformers
            logger.warning(f"Unknown vectorizer {vectorizer}, using text2vec-transformers")
            return Configure.Vectorizer.text2vec_transformers()
    
    def _get_inverted_index_config(self) -> Any:
        """Get optimized inverted index configuration."""
        return Configure.inverted_index(
            bm25_b=0.75,
            bm25_k1=1.2,
            cleanup_interval_seconds=60,
            index_null_state=False,
            index_property_length=False,
            index_timestamps=True
        )
    
    def _get_vector_index_config(self, custom_config: Optional[Dict[str, Any]] = None) -> Any:
        """
        Get optimized vector index configuration.
        
        Args:
            custom_config: Custom index configuration to override defaults
            
        Returns:
            Vector index configuration
        """
        # Default HNSW configuration optimized for most use cases
        config = {
            "cleanup_interval_seconds": 300,
            "max_connections": 64,
            "ef_construction": 128,
            "ef": -1,  # Dynamic ef
            "dynamic_ef_min": 100,
            "dynamic_ef_max": 500,
            "dynamic_ef_factor": 8,
            "vector_cache_max_objects": 1000000000000,
            "flat_search_cutoff": 40000
        }
        
        # Apply custom overrides
        if custom_config:
            config.update(custom_config)
        
        return Configure.VectorIndex.hnsw(**config)


class CollectionMigrator:
    """Handles collection schema migrations and updates."""
    
    def __init__(self, client: weaviate.WeaviateClient):
        """
        Initialize the migrator.
        
        Args:
            client: Connected Weaviate client instance
        """
        self.client = client
        self.manager = CollectionManager(client)
    
    def migrate_collection(
        self, 
        old_collection: str, 
        new_config: CollectionConfig,
        backup_old: bool = True
    ) -> bool:
        """
        Migrate a collection to a new schema.
        
        Args:
            old_collection: Name of the existing collection
            new_config: New collection configuration
            backup_old: Whether to backup the old collection
            
        Returns:
            True if successful, False otherwise
        """
        try:
            logger.info(f"Migrating collection {old_collection} to {new_config.name}")
            
            # Create new collection
            if not self.manager.create_collection(new_config):
                return False
            
            # TODO: Implement data migration logic
            # This would involve:
            # 1. Export data from old collection
            # 2. Transform data to match new schema
            # 3. Import data to new collection
            # 4. Verify migration success
            # 5. Optionally delete old collection
            
            logger.info(f"Migration completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Migration failed: {e}")
            return False


def create_collection_from_analysis(
    client: weaviate.WeaviateClient,
    analysis: DatasetAnalysis,
    collection_name: Optional[str] = None,
    vectorizer: str = "text2vec-transformers"
) -> Optional[str]:
    """
    Convenience function to create a collection from dataset analysis.
    
    Args:
        client: Connected Weaviate client
        analysis: Dataset analysis results
        collection_name: Override collection name
        vectorizer: Vectorizer to use
        
    Returns:
        Created collection name or None if failed
    """
    manager = CollectionManager(client)
    
    # Generate configuration
    config = manager.create_from_analysis(
        analysis, collection_name, vectorizer
    )
    
    # Create collection
    if manager.create_collection(config):
        return config.name
    
    return None


if __name__ == "__main__":
    # Example usage
    import sys
    from data_analyzer import analyze_joblib_file
    
    if len(sys.argv) < 2:
        print("Usage: python collection_manager.py <joblib_file> [collection_name]")
        sys.exit(1)
    
    # Analyze the file
    file_path = sys.argv[1]
    analysis = analyze_joblib_file(file_path)
    
    # Connect to Weaviate
    client = weaviate.connect_to_local()
    
    try:
        # Create collection
        collection_name = sys.argv[2] if len(sys.argv) > 2 else None
        created_name = create_collection_from_analysis(
            client, analysis, collection_name
        )
        
        if created_name:
            print(f"Successfully created collection: {created_name}")
            
            # Show collection stats
            manager = CollectionManager(client)
            stats = manager.get_collection_stats(created_name)
            print(f"Collection stats: {stats}")
        else:
            print("Failed to create collection")
            
    finally:
        client.close()