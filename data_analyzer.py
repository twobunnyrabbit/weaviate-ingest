"""
Data structure analysis module for joblib datasets.

This module provides functionality to:
- Load and inspect joblib-formatted datasets
- Infer data structure and types for Weaviate schema generation
- Validate data quality and identify potential issues
- Determine optimal vectorization strategies
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union, Tuple
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from collections import Counter, defaultdict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class PropertyInfo:
    """Information about a data property for schema generation."""
    name: str
    weaviate_type: str  # text, number, int, boolean, date, text[], etc.
    is_array: bool = False
    should_vectorize: bool = False
    sample_values: List[Any] = field(default_factory=list)
    null_count: int = 0
    total_count: int = 0
    unique_count: int = 0
    description: str = ""


@dataclass
class DatasetAnalysis:
    """Complete analysis of a dataset for Weaviate ingestion."""
    file_path: Path
    total_records: int
    properties: Dict[str, PropertyInfo]
    data_sample: List[Dict[str, Any]]
    vectorizable_fields: List[str]
    issues: List[str] = field(default_factory=list)
    suggested_collection_name: str = ""


class DataTypeInferrer:
    """Infers Weaviate-compatible data types from Python values."""
    
    @staticmethod
    def infer_weaviate_type(values: List[Any]) -> Tuple[str, bool]:
        """
        Infer Weaviate data type from a list of sample values.
        
        Returns:
            Tuple of (weaviate_type, is_array)
        """
        # Filter out None values for type inference
        non_null_values = [v for v in values if v is not None]
        
        if not non_null_values:
            return "text", False
        
        # Check if all values are arrays/lists
        all_arrays = all(isinstance(v, (list, np.ndarray)) for v in non_null_values)
        if all_arrays:
            # Flatten arrays to analyze element types
            flattened = []
            for v in non_null_values:
                if isinstance(v, np.ndarray):
                    flattened.extend(v.flatten().tolist())
                else:
                    flattened.extend(v)
            
            element_type, _ = DataTypeInferrer.infer_weaviate_type(flattened)
            return element_type, True
        
        # Analyze scalar types
        type_counts = Counter()
        for value in non_null_values:
            python_type = type(value).__name__
            type_counts[python_type] += 1
        
        most_common_type = type_counts.most_common(1)[0][0]
        
        # Map Python types to Weaviate types
        type_mapping = {
            'str': 'text',
            'int': 'int',
            'float': 'number',
            'bool': 'boolean',
            'datetime': 'date',
            'date': 'date',
            'numpy.int64': 'int',
            'numpy.float64': 'number',
            'numpy.bool_': 'boolean',
        }
        
        weaviate_type = type_mapping.get(most_common_type, 'text')
        
        # Special handling for potential dates in strings
        if weaviate_type == 'text':
            if DataTypeInferrer._looks_like_dates(non_null_values):
                weaviate_type = 'date'
        
        return weaviate_type, False
    
    @staticmethod
    def _looks_like_dates(values: List[Any]) -> bool:
        """Check if string values look like dates."""
        if len(values) < 3:  # Need sufficient samples
            return False
        
        date_patterns = [
            r'\d{4}-\d{2}-\d{2}',  # YYYY-MM-DD
            r'\d{2}/\d{2}/\d{4}',  # MM/DD/YYYY
            r'\d{4}/\d{2}/\d{2}',  # YYYY/MM/DD
        ]
        
        import re
        date_like_count = 0
        
        for value in values[:10]:  # Check first 10 samples
            if isinstance(value, str):
                for pattern in date_patterns:
                    if re.match(pattern, value.strip()):
                        date_like_count += 1
                        break
        
        return date_like_count >= len(values[:10]) * 0.8  # 80% look like dates


class TextAnalyzer:
    """Analyzes text fields to determine vectorization suitability."""
    
    MIN_TEXT_LENGTH = 10
    MIN_UNIQUE_RATIO = 0.1  # Minimum ratio of unique values for vectorization
    
    @staticmethod
    def should_vectorize(values: List[Any], property_name: str) -> bool:
        """
        Determine if a text field should be vectorized.
        
        Args:
            values: List of property values
            property_name: Name of the property
        
        Returns:
            Boolean indicating if field should be vectorized
        """
        # Skip non-text fields
        text_values = [str(v) for v in values if v is not None and str(v).strip()]
        
        if not text_values:
            return False
        
        # Skip fields that look like IDs or codes
        if TextAnalyzer._looks_like_identifier(property_name):
            return False
        
        # Check average text length
        avg_length = sum(len(text) for text in text_values) / len(text_values)
        if avg_length < TextAnalyzer.MIN_TEXT_LENGTH:
            return False
        
        # Check uniqueness - vectorize fields with diverse content
        unique_ratio = len(set(text_values)) / len(text_values)
        if unique_ratio < TextAnalyzer.MIN_UNIQUE_RATIO:
            return False
        
        # Check if content looks like natural language
        if not TextAnalyzer._looks_like_natural_language(text_values):
            return False
        
        return True
    
    @staticmethod
    def _looks_like_identifier(property_name: str) -> bool:
        """Check if property name suggests it's an identifier field."""
        identifier_patterns = [
            'id', 'uuid', 'key', 'code', 'ref', 'url', 'uri', 'path',
            'hash', 'token', 'serial', 'number', 'index'
        ]
        
        name_lower = property_name.lower()
        return any(pattern in name_lower for pattern in identifier_patterns)
    
    @staticmethod
    def _looks_like_natural_language(text_values: List[str]) -> bool:
        """Check if text values look like natural language content."""
        # Sample a few values for analysis
        sample_texts = text_values[:min(5, len(text_values))]
        
        natural_language_indicators = 0
        
        for text in sample_texts:
            # Check for common natural language features
            if ' ' in text:  # Contains spaces (likely sentences)
                natural_language_indicators += 1
            if any(char.islower() for char in text):  # Contains lowercase
                natural_language_indicators += 1
            if len(text.split()) > 3:  # More than 3 words
                natural_language_indicators += 1
        
        # At least 60% of samples should have natural language indicators
        return natural_language_indicators >= len(sample_texts) * 0.6


class JobLibAnalyzer:
    """Main analyzer for joblib datasets."""
    
    def __init__(self, max_sample_size: int = 1000):
        """
        Initialize the analyzer.
        
        Args:
            max_sample_size: Maximum number of records to analyze for schema inference
        """
        self.max_sample_size = max_sample_size
    
    def analyze_file(self, file_path: Union[str, Path]) -> DatasetAnalysis:
        """
        Analyze a joblib file and generate schema information.
        
        Args:
            file_path: Path to the joblib file
            
        Returns:
            DatasetAnalysis containing schema and metadata information
        """
        file_path = Path(file_path)
        logger.info(f"Analyzing joblib file: {file_path}")
        
        try:
            # Load the joblib file
            data = joblib.load(file_path)
            
            # Convert to standardized format
            records = self._normalize_data(data)
            
            if not records:
                raise ValueError("No valid records found in the dataset")
            
            # Sample data for analysis
            sample_records = self._sample_data(records)
            
            # Analyze properties
            properties = self._analyze_properties(sample_records)
            
            # Identify vectorizable fields
            vectorizable_fields = [
                name for name, prop in properties.items() 
                if prop.should_vectorize
            ]
            
            # Generate analysis results
            analysis = DatasetAnalysis(
                file_path=file_path,
                total_records=len(records),
                properties=properties,
                data_sample=sample_records[:10],  # Keep small sample for preview
                vectorizable_fields=vectorizable_fields,
                suggested_collection_name=self._suggest_collection_name(file_path)
            )
            
            # Add validation issues
            analysis.issues = self._validate_data(analysis)
            
            logger.info(f"Analysis complete: {len(properties)} properties, "
                       f"{len(vectorizable_fields)} vectorizable fields")
            
            return analysis
            
        except Exception as e:
            logger.error(f"Failed to analyze {file_path}: {str(e)}")
            raise
    
    def _normalize_data(self, data: Any) -> List[Dict[str, Any]]:
        """
        Convert various data formats to a list of dictionaries.
        
        Args:
            data: Raw data from joblib file
            
        Returns:
            List of record dictionaries
        """
        if isinstance(data, pd.DataFrame):
            return data.to_dict('records')
        
        elif isinstance(data, dict):
            # Check if it's a single record or multiple records
            if all(isinstance(v, (list, np.ndarray)) for v in data.values()):
                # Multiple records in columnar format
                return pd.DataFrame(data).to_dict('records')
            else:
                # Single record
                return [data]
        
        elif isinstance(data, (list, np.ndarray)):
            if len(data) == 0:
                return []
            
            # Check first element to determine structure
            first_elem = data[0]
            if isinstance(first_elem, dict):
                return list(data)
            elif isinstance(first_elem, (list, tuple)):
                # Convert to records with generic names
                return [
                    {f"field_{i}": val for i, val in enumerate(record)}
                    for record in data
                ]
            else:
                # Single column of values
                return [{"value": val} for val in data]
        
        else:
            # Single value
            return [{"value": data}]
    
    def _sample_data(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Sample records for analysis while preserving data diversity."""
        if len(records) <= self.max_sample_size:
            return records
        
        # Use systematic sampling to preserve data distribution
        step = len(records) // self.max_sample_size
        return [records[i] for i in range(0, len(records), step)]
    
    def _analyze_properties(self, records: List[Dict[str, Any]]) -> Dict[str, PropertyInfo]:
        """Analyze properties across all records."""
        if not records:
            return {}
        
        # Collect all possible property names
        all_properties = set()
        for record in records:
            all_properties.update(record.keys())
        
        properties = {}
        
        # Reserved property names in Weaviate
        reserved_names = {'id', '_id', 'uuid', '_uuid'}
        
        for prop_name in all_properties:
            # Rename reserved properties
            display_name = prop_name
            if prop_name.lower() in reserved_names:
                display_name = f"{prop_name}_value"
            # Collect all values for this property
            values = []
            null_count = 0
            
            for record in records:
                if prop_name in record:
                    val = record[prop_name]
                    if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
                        null_count += 1
                    else:
                        values.append(val)
                else:
                    null_count += 1
            
            # Infer type and characteristics
            weaviate_type, is_array = DataTypeInferrer.infer_weaviate_type(values)
            
            # Determine if should vectorize
            should_vectorize = False
            if weaviate_type == "text" and not is_array:
                should_vectorize = TextAnalyzer.should_vectorize(values, prop_name)
            
            # Create property info
            prop_info = PropertyInfo(
                name=display_name,
                weaviate_type=weaviate_type + ("[]" if is_array else ""),
                is_array=is_array,
                should_vectorize=should_vectorize,
                sample_values=values[:5],  # Keep small sample
                null_count=null_count,
                total_count=len(records),
                unique_count=len(set(str(v) for v in values)),
                description=self._generate_property_description(display_name, values)
            )
            
            # Store with original name as key but display_name as property name
            properties[prop_name] = prop_info
        
        return properties
    
    def _generate_property_description(self, prop_name: str, values: List[Any]) -> str:
        """Generate a descriptive string for the property."""
        if not values:
            return f"The {prop_name} property"
        
        # Basic description based on property name and type
        desc_parts = [f"The {prop_name.replace('_', ' ')} property"]
        
        # Add context based on values
        if len(values) > 0:
            sample_val = str(values[0])
            if len(sample_val) > 50:
                desc_parts.append("containing detailed information")
            elif any(word in prop_name.lower() for word in ['description', 'summary', 'content', 'text']):
                desc_parts.append("containing textual content")
            elif 'date' in prop_name.lower() or 'time' in prop_name.lower():
                desc_parts.append("containing temporal information")
            elif any(word in prop_name.lower() for word in ['id', 'key', 'ref']):
                desc_parts.append("serving as an identifier")
        
        return " ".join(desc_parts)
    
    def _suggest_collection_name(self, file_path: Path) -> str:
        """Suggest a collection name based on file path."""
        # Use filename without extension, capitalize first letter
        name = file_path.stem.replace('_', '').replace('-', '')
        return name.capitalize() if name else "Dataset"
    
    def _validate_data(self, analysis: DatasetAnalysis) -> List[str]:
        """Validate the analyzed data and return list of issues."""
        issues = []
        
        # Check for empty dataset
        if analysis.total_records == 0:
            issues.append("Dataset is empty")
            return issues
        
        # Check for properties with too many null values
        for name, prop in analysis.properties.items():
            null_ratio = prop.null_count / prop.total_count
            if null_ratio > 0.8:
                issues.append(f"Property '{name}' has {null_ratio:.1%} null values")
        
        # Check if any vectorizable fields exist
        if not analysis.vectorizable_fields:
            issues.append("No fields suitable for vectorization found")
        
        # Check for very low unique values in text fields
        for name, prop in analysis.properties.items():
            if prop.weaviate_type == "text" and prop.unique_count == 1:
                issues.append(f"Text property '{name}' has only one unique value")
        
        return issues


def analyze_joblib_file(file_path: Union[str, Path]) -> DatasetAnalysis:
    """
    Convenience function to analyze a single joblib file.
    
    Args:
        file_path: Path to the joblib file
        
    Returns:
        DatasetAnalysis containing schema and metadata information
    """
    analyzer = JobLibAnalyzer()
    return analyzer.analyze_file(file_path)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python data_analyzer.py <joblib_file>")
        sys.exit(1)
    
    file_path = sys.argv[1]
    analysis = analyze_joblib_file(file_path)
    
    print(f"\nAnalysis Results for: {analysis.file_path}")
    print(f"Total Records: {analysis.total_records}")
    print(f"Properties: {len(analysis.properties)}")
    print(f"Vectorizable Fields: {', '.join(analysis.vectorizable_fields)}")
    
    if analysis.issues:
        print("\nIssues Found:")
        for issue in analysis.issues:
            print(f"  - {issue}")
    
    print("\nProperty Details:")
    for name, prop in analysis.properties.items():
        vectorize_marker = " [VECTORIZE]" if prop.should_vectorize else ""
        print(f"  {name}: {prop.weaviate_type}{vectorize_marker}")
        print(f"    Null: {prop.null_count}/{prop.total_count}, "
              f"Unique: {prop.unique_count}")