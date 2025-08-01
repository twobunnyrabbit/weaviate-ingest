"""
Data transformation and preparation module.

This module provides functionality to:
- Transform raw data into Weaviate-compatible format
- Handle data type conversions and validation
- Prepare data for batch import operations
- Generate UUIDs and manage object metadata
"""

import logging
import uuid
from typing import Any, Dict, List, Optional, Union, Generator, Tuple
from datetime import datetime, date
import numpy as np
import pandas as pd
from dataclasses import dataclass
from data_analyzer import DatasetAnalysis, PropertyInfo

logger = logging.getLogger(__name__)


@dataclass
class TransformedObject:
    """Represents a transformed data object ready for Weaviate import."""
    uuid: str
    properties: Dict[str, Any]
    vector: Optional[List[float]] = None
    tenant: Optional[str] = None


@dataclass
class TransformationStats:
    """Statistics from data transformation process."""
    total_records: int
    successful_transforms: int
    failed_transforms: int
    skipped_records: int
    validation_errors: List[str]
    
    @property
    def success_rate(self) -> float:
        """Calculate transformation success rate."""
        if self.total_records == 0:
            return 0.0
        return self.successful_transforms / self.total_records


class DataTypeConverter:
    """Converts Python data types to Weaviate-compatible formats."""
    
    @staticmethod
    def convert_value(value: Any, target_type: str) -> Any:
        """
        Convert a value to the target Weaviate data type.
        
        Args:
            value: Raw value to convert
            target_type: Target Weaviate data type (e.g., 'text', 'number', 'int')
            
        Returns:
            Converted value or None if conversion fails
        """
        if value is None:
            return None
        
        try:
            if target_type == "text":
                return DataTypeConverter._to_text(value)
            elif target_type == "text[]":
                return DataTypeConverter._to_text_array(value)
            elif target_type == "number":
                return DataTypeConverter._to_number(value)
            elif target_type == "number[]":
                return DataTypeConverter._to_number_array(value)
            elif target_type == "int":
                return DataTypeConverter._to_int(value)
            elif target_type == "int[]":
                return DataTypeConverter._to_int_array(value)
            elif target_type == "boolean":
                return DataTypeConverter._to_boolean(value)
            elif target_type == "boolean[]":
                return DataTypeConverter._to_boolean_array(value)
            elif target_type == "date":
                return DataTypeConverter._to_date(value)
            elif target_type == "date[]":
                return DataTypeConverter._to_date_array(value)
            elif target_type == "uuid":
                return DataTypeConverter._to_uuid(value)
            elif target_type == "geoCoordinates":
                return DataTypeConverter._to_geo_coordinates(value)
            else:
                # Default to text conversion
                return DataTypeConverter._to_text(value)
                
        except Exception as e:
            logger.warning(f"Failed to convert value {value} to {target_type}: {e}")
            return None
    
    @staticmethod
    def _to_text(value: Any) -> str:
        """Convert value to text."""
        if isinstance(value, str):
            return value.strip()
        elif isinstance(value, (int, float, bool)):
            return str(value)
        elif isinstance(value, (list, np.ndarray)):
            # Convert array to space-separated string
            return " ".join(str(item) for item in value)
        else:
            return str(value)
    
    @staticmethod
    def _to_text_array(value: Any) -> List[str]:
        """Convert value to text array."""
        if isinstance(value, str):
            # Split by common delimiters
            for delimiter in [',', ';', '|', '\n']:
                if delimiter in value:
                    return [item.strip() for item in value.split(delimiter) if item.strip()]
            return [value.strip()]
        elif isinstance(value, (list, np.ndarray)):
            return [str(item).strip() for item in value]
        else:
            return [str(value)]
    
    @staticmethod
    def _to_number(value: Any) -> float:
        """Convert value to number (float)."""
        if isinstance(value, (int, float)):
            return float(value)
        elif isinstance(value, np.number):
            return float(value)
        elif isinstance(value, str):
            # Try to parse as number
            cleaned = value.strip().replace(',', '')  # Remove thousands separators
            return float(cleaned)
        else:
            return float(value)
    
    @staticmethod
    def _to_number_array(value: Any) -> List[float]:
        """Convert value to number array."""
        if isinstance(value, (list, np.ndarray)):
            return [DataTypeConverter._to_number(item) for item in value]
        else:
            return [DataTypeConverter._to_number(value)]
    
    @staticmethod
    def _to_int(value: Any) -> int:
        """Convert value to integer."""
        if isinstance(value, int):
            return value
        elif isinstance(value, float):
            return int(value)
        elif isinstance(value, np.number):
            return int(value)
        elif isinstance(value, str):
            cleaned = value.strip().replace(',', '')
            return int(float(cleaned))  # Parse as float first to handle decimals
        else:
            return int(value)
    
    @staticmethod
    def _to_int_array(value: Any) -> List[int]:
        """Convert value to integer array."""
        if isinstance(value, (list, np.ndarray)):
            return [DataTypeConverter._to_int(item) for item in value]
        else:
            return [DataTypeConverter._to_int(value)]
    
    @staticmethod
    def _to_boolean(value: Any) -> bool:
        """Convert value to boolean."""
        if isinstance(value, bool):
            return value
        elif isinstance(value, (int, float)):
            return bool(value)
        elif isinstance(value, str):
            value_lower = value.lower().strip()
            if value_lower in ['true', '1', 'yes', 'y', 'on']:
                return True
            elif value_lower in ['false', '0', 'no', 'n', 'off']:
                return False
            else:
                return bool(value)
        else:
            return bool(value)
    
    @staticmethod
    def _to_boolean_array(value: Any) -> List[bool]:
        """Convert value to boolean array."""
        if isinstance(value, (list, np.ndarray)):
            return [DataTypeConverter._to_boolean(item) for item in value]
        else:
            return [DataTypeConverter._to_boolean(value)]
    
    @staticmethod
    def _to_date(value: Any) -> str:
        """Convert value to ISO date string."""
        if isinstance(value, str):
            # Try to parse common date formats
            date_formats = [
                "%Y-%m-%d",
                "%Y/%m/%d",
                "%m/%d/%Y",
                "%d/%m/%Y",
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
            ]
            
            for fmt in date_formats:
                try:
                    dt = datetime.strptime(value.strip(), fmt)
                    return dt.isoformat()
                except ValueError:
                    continue
            
            # If no format matches, return as-is
            return value
        elif isinstance(value, datetime):
            return value.isoformat()
        elif isinstance(value, date):
            # Convert date to datetime with midnight time and make it RFC3339 compliant
            dt = datetime.combine(value, datetime.min.time())
            return dt.isoformat() + "Z"
        else:
            return str(value)
    
    @staticmethod
    def _to_date_array(value: Any) -> List[str]:
        """Convert value to date array."""
        if isinstance(value, (list, np.ndarray)):
            return [DataTypeConverter._to_date(item) for item in value]
        else:
            return [DataTypeConverter._to_date(value)]
    
    @staticmethod
    def _to_uuid(value: Any) -> str:
        """Convert value to UUID string."""
        if isinstance(value, str):
            # Validate if it's already a valid UUID
            try:
                uuid.UUID(value)
                return value
            except ValueError:
                # Generate new UUID based on the string
                return str(uuid.uuid5(uuid.NAMESPACE_DNS, value))
        else:
            # Generate UUID from string representation
            return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(value)))
    
    @staticmethod
    def _to_geo_coordinates(value: Any) -> Dict[str, float]:
        """Convert value to geo coordinates."""
        if isinstance(value, dict):
            if 'latitude' in value and 'longitude' in value:
                return {
                    'latitude': float(value['latitude']),
                    'longitude': float(value['longitude'])
                }
            elif 'lat' in value and 'lon' in value:
                return {
                    'latitude': float(value['lat']),
                    'longitude': float(value['lon'])
                }
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            return {
                'latitude': float(value[0]),
                'longitude': float(value[1])
            }
        elif isinstance(value, str):
            # Try to parse "lat,lon" format
            parts = value.split(',')
            if len(parts) == 2:
                return {
                    'latitude': float(parts[0].strip()),
                    'longitude': float(parts[1].strip())
                }
        
        raise ValueError(f"Cannot convert {value} to geo coordinates")


class DataValidator:
    """Validates transformed data before import."""
    
    @staticmethod
    def validate_object(
        obj: Dict[str, Any], 
        analysis: DatasetAnalysis
    ) -> Tuple[bool, List[str]]:
        """
        Validate a transformed object against the expected schema.
        
        Args:
            obj: Transformed object properties
            analysis: Original dataset analysis for validation
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check required properties
        for prop_name, prop_info in analysis.properties.items():
            if prop_info.name not in obj:  # Use the Weaviate property name
                # Check if property is required (has low null rate)
                null_rate = prop_info.null_count / prop_info.total_count
                if null_rate < 0.5:  # Less than 50% null values means somewhat required
                    errors.append(f"Missing expected property: {prop_info.name}")
        
        # Validate property values
        for prop_name, value in obj.items():
            if prop_name in analysis.properties:
                prop_info = analysis.properties[prop_name]
                
                # Type validation
                if not DataValidator._validate_type(value, prop_info.weaviate_type):
                    errors.append(f"Invalid type for {prop_name}: expected {prop_info.weaviate_type}")
                
                # Value validation
                if not DataValidator._validate_value(value, prop_info):
                    errors.append(f"Invalid value for {prop_name}: {value}")
        
        return len(errors) == 0, errors
    
    @staticmethod
    def _validate_type(value: Any, expected_type: str) -> bool:
        """Validate that a value matches the expected type."""
        if value is None:
            return True  # None is valid for any type
        
        if expected_type == "text":
            return isinstance(value, str)
        elif expected_type == "text[]":
            return isinstance(value, list) and all(isinstance(item, str) for item in value)
        elif expected_type == "number":
            return isinstance(value, (int, float))
        elif expected_type == "number[]":
            return isinstance(value, list) and all(isinstance(item, (int, float)) for item in value)
        elif expected_type == "int":
            return isinstance(value, int)
        elif expected_type == "int[]":
            return isinstance(value, list) and all(isinstance(item, int) for item in value)
        elif expected_type == "boolean":
            return isinstance(value, bool)
        elif expected_type == "boolean[]":
            return isinstance(value, list) and all(isinstance(item, bool) for item in value)
        elif expected_type == "date":
            return isinstance(value, str)  # Dates are stored as ISO strings
        elif expected_type == "uuid":
            return isinstance(value, str)
        elif expected_type == "geoCoordinates":
            return isinstance(value, dict) and 'latitude' in value and 'longitude' in value
        
        return True  # Default to valid for unknown types
    
    @staticmethod
    def _validate_value(value: Any, prop_info: PropertyInfo) -> bool:
        """Validate a specific value against property constraints."""
        if value is None:
            return True
        
        # Text length validation
        if prop_info.weaviate_type == "text" and isinstance(value, str):
            if len(value) > 65535:  # Weaviate text limit
                return False
        
        # Array length validation
        if prop_info.is_array and isinstance(value, list):
            if len(value) > 1000:  # Reasonable array limit
                return False
        
        return True


class DataTransformer:
    """Main data transformation class."""
    
    def __init__(self, analysis: DatasetAnalysis):
        """
        Initialize the transformer with dataset analysis.
        
        Args:
            analysis: Dataset analysis results
        """
        self.analysis = analysis
        self.stats = TransformationStats(
            total_records=0,
            successful_transforms=0,
            failed_transforms=0,
            skipped_records=0,
            validation_errors=[]
        )
    
    def transform_records(
        self, 
        records: List[Dict[str, Any]],
        generate_uuids: bool = True,
        validate: bool = True,
        tenant: Optional[str] = None
    ) -> Generator[TransformedObject, None, None]:
        """
        Transform a list of records into Weaviate-compatible objects.
        
        Args:
            records: Raw data records
            generate_uuids: Whether to generate UUIDs for objects
            validate: Whether to validate transformed objects
            tenant: Optional tenant name for multi-tenancy
            
        Yields:
            TransformedObject instances ready for import
        """
        self.stats.total_records = len(records)
        
        for record in records:
            try:
                # Transform the record
                transformed_props = self._transform_record(record)
                
                # Skip empty records
                if not transformed_props:
                    self.stats.skipped_records += 1
                    continue
                
                # Generate UUID
                object_uuid = self._generate_uuid(record) if generate_uuids else None
                
                # Create transformed object
                transformed_obj = TransformedObject(
                    uuid=object_uuid,
                    properties=transformed_props,
                    tenant=tenant
                )
                
                # Validate if requested
                if validate:
                    is_valid, errors = DataValidator.validate_object(
                        transformed_props, self.analysis
                    )
                    
                    if not is_valid:
                        self.stats.validation_errors.extend(errors)
                        self.stats.failed_transforms += 1
                        logger.warning(f"Validation failed for record: {errors}")
                        continue
                
                self.stats.successful_transforms += 1
                yield transformed_obj
                
            except Exception as e:
                self.stats.failed_transforms += 1
                logger.error(f"Failed to transform record: {e}")
                continue
    
    def _transform_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Transform a single record."""
        transformed = {}
        
        for prop_name, prop_info in self.analysis.properties.items():
            if prop_name in record:
                raw_value = record[prop_name]
                
                # Skip None/empty values
                if raw_value is None or raw_value == "":
                    continue
                
                # Convert to target type
                converted_value = DataTypeConverter.convert_value(
                    raw_value, prop_info.weaviate_type
                )
                
                if converted_value is not None:
                    # Use the Weaviate-compatible property name
                    transformed[prop_info.name] = converted_value
        
        return transformed
    
    def _generate_uuid(self, record: Dict[str, Any]) -> str:
        """Generate a UUID for a record."""
        # Try to use existing ID fields
        id_fields = ['id', 'uuid', '_id', 'key', 'identifier']
        
        for field in id_fields:
            if field in record and record[field] is not None:
                return str(uuid.uuid5(uuid.NAMESPACE_DNS, str(record[field])))
        
        # Generate UUID from record content hash
        content_str = str(sorted(record.items()))
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, content_str))
    
    def get_transformation_stats(self) -> TransformationStats:
        """Get transformation statistics."""
        return self.stats


def transform_joblib_data(
    analysis: DatasetAnalysis,
    records: List[Dict[str, Any]],
    **kwargs
) -> Tuple[List[TransformedObject], TransformationStats]:
    """
    Convenience function to transform joblib data.
    
    Args:
        analysis: Dataset analysis results
        records: Raw data records
        **kwargs: Additional transformation options
        
    Returns:
        Tuple of (transformed_objects, transformation_stats)
    """
    transformer = DataTransformer(analysis)
    
    transformed_objects = list(transformer.transform_records(records, **kwargs))
    stats = transformer.get_transformation_stats()
    
    return transformed_objects, stats


if __name__ == "__main__":
    # Example usage
    import sys
    import joblib
    from data_analyzer import analyze_joblib_file
    
    if len(sys.argv) < 2:
        print("Usage: python data_transformer.py <joblib_file>")
        sys.exit(1)
    
    # Analyze and transform data
    file_path = sys.argv[1]
    analysis = analyze_joblib_file(file_path)
    
    # Load raw data
    raw_data = joblib.load(file_path)
    
    # Convert to records format
    if isinstance(raw_data, pd.DataFrame):
        records = raw_data.to_dict('records')
    elif isinstance(raw_data, list):
        records = raw_data
    else:
        records = [raw_data]
    
    # Transform data
    transformed_objects, stats = transform_joblib_data(analysis, records)
    
    print(f"\nTransformation Results:")
    print(f"Total Records: {stats.total_records}")
    print(f"Successfully Transformed: {stats.successful_transforms}")
    print(f"Failed: {stats.failed_transforms}")
    print(f"Skipped: {stats.skipped_records}")
    print(f"Success Rate: {stats.success_rate:.2%}")
    
    if stats.validation_errors:
        print(f"\nValidation Errors:")
        for error in stats.validation_errors[:5]:  # Show first 5 errors
            print(f"  - {error}")
    
    # Show sample transformed objects
    print(f"\nSample Transformed Objects:")
    for i, obj in enumerate(transformed_objects[:3]):
        print(f"Object {i+1}:")
        print(f"  UUID: {obj.uuid}")
        print(f"  Properties: {len(obj.properties)}")
        for key, value in list(obj.properties.items())[:3]:
            print(f"    {key}: {value}")
        print()