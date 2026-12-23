import numpy as np
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass
import re
import os


@dataclass
class CVRPInstance:
    """Efficient data structure for CVRP instances."""
    
    name: str
    comment: str
    dimension: int
    capacity: int
    
    # Core data arrays.
    coordinates: np.ndarray  
    demands: np.ndarray      
    depot_idx: int          # Index of the depot (usually 0)
    
    # Optional metadata
    optimal_value: Optional[int] = None
    num_vehicles: Optional[int] = None
    edge_weight_type: str = "EUC_2D"
    
    def __post_init__(self):
        """Validate and optimize data after initialization."""
        # Ensure arrays are using efficient dtypes
        if self.coordinates.dtype != np.float32:
            self.coordinates = self.coordinates.astype(np.float32)
        if self.demands.dtype != np.int32:
            self.demands = self.demands.astype(np.int32)
    
    @property
    def customers(self) -> np.ndarray:
        """Get customer indices (excluding depot)."""
        return np.arange(1, self.dimension)
    
    @property
    def depot_coordinates(self) -> np.ndarray:
        """Get depot coordinates."""
        return self.coordinates[self.depot_idx]
    
    @property
    def customer_coordinates(self) -> np.ndarray:
        """Get customer coordinates (excluding depot)."""
        return self.coordinates[1:]
    
    @property
    def customer_demands(self) -> np.ndarray:
        """Get customer demands (excluding depot)."""
        return self.demands[1:]
    
    def distance_matrix(self, use_cache: bool = True) -> np.ndarray:
        """Compute Euclidean distance matrix efficiently."""
        if hasattr(self, '_distance_matrix') and use_cache:
            return self._distance_matrix
            
        # Vectorized distance computation
        coords = self.coordinates
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        distances = np.sqrt(np.sum(diff ** 2, axis=2))
        
        if use_cache:
            self._distance_matrix = distances.astype(np.float32)
            return self._distance_matrix
        
        return distances.astype(np.float32)
    
    def memory_usage(self) -> Dict[str, float]:
        """Calculate memory usage in MB."""
        usage = {
            'coordinates': self.coordinates.nbytes / 1024 / 1024,
            'demands': self.demands.nbytes / 1024 / 1024,
        }
        
        if hasattr(self, '_distance_matrix'):
            usage['distance_matrix'] = self._distance_matrix.nbytes / 1024 / 1024
        
        usage['total'] = sum(usage.values())
        return usage
    
    

class CVRPLoader:
    """Efficient loader for CVRP instances from .vrp files."""
    
    @staticmethod
    def load(filepath: Union[str, os.PathLike]) -> CVRPInstance:
        """Load a CVRP instance from a .vrp file efficiently."""
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f.readlines()]
        
        # Parse header information.
        metadata = CVRPLoader._parse_header(lines)
        
        # Pre-allocate arrays for efficiency.
        dimension = metadata['dimension']
        coordinates = np.zeros((dimension, 2), dtype=np.float32)
        demands = np.zeros(dimension, dtype=np.int32)
        
        # Parse sections efficintly
        CVRPLoader._parse_coordinates(lines, coordinates)
        CVRPLoader._parse_demands(lines, demands)
        depot_idx = CVRPLoader._parse_depot(lines)
        
        # Extract optional values from comment.
        optimal_value, num_vehicles = CVRPLoader._extract_comment_info(metadata.get('comment', ''))
        
        return CVRPInstance(
            name=metadata.get('name', 'Unknown'),
            comment=metadata.get('comment', ''),
            dimension=dimension,
            capacity=metadata['capacity'],
            coordinates=coordinates,
            demands=demands,
            depot_idx=depot_idx,
            optimal_value=optimal_value,
            num_vehicles=num_vehicles,
            edge_weight_type=metadata.get('edge_weight_type', 'EUC_2D')
        )
    
    @staticmethod
    def _parse_header(lines: list) -> Dict[str, Any]:
        """Parse header information from VRP file."""
        metadata = {}
        
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                key = key.strip().lower()
                value = value.strip()
                
                if key == 'name':
                    metadata['name'] = value
                elif key == 'comment':
                    metadata['comment'] = value
                elif key == 'dimension':
                    metadata['dimension'] = int(value)
                elif key == 'capacity':
                    metadata['capacity'] = int(value)
                elif key == 'edge_weight_type':
                    metadata['edge_weight_type'] = value
        
        return metadata
    
    @staticmethod
    def _parse_coordinates(lines: list, coordinates: np.ndarray) -> None:
        """Parse node coordinates efficiently."""
        in_coord_section = False
        
        for line in lines:
            if line.startswith('NODE_COORD_SECTION'):
                in_coord_section = True
                continue
            elif line.startswith('DEMAND_SECTION') or line.startswith('DEPOT_SECTION'):
                break
            elif in_coord_section and line and not line.startswith('EOF'):
                parts = line.split()
                if len(parts) >= 3:
                    idx = int(parts[0]) - 1  # Convert to 0-based indexing
                    if 0 <= idx < len(coordinates):
                        coordinates[idx] = [float(parts[1]), float(parts[2])]
    
    @staticmethod
    def _parse_demands(lines: list, demands: np.ndarray) -> None:
        """Parse demand values efficiently."""
        in_demand_section = False
        
        for line in lines:
            if line.startswith('DEMAND_SECTION'):
                in_demand_section = True
                continue
            elif line.startswith('DEPOT_SECTION') or line.startswith('EOF'):
                break
            elif in_demand_section and line:
                parts = line.split()
                if len(parts) >= 2:
                    idx = int(parts[0]) - 1  # Convert to 0-based indexing
                    if 0 <= idx < len(demands):
                        demands[idx] = int(parts[1])
    
    @staticmethod
    def _parse_depot(lines: list) -> int:
        """Parse depot information."""
        in_depot_section = False
        
        for line in lines:
            if line.startswith('DEPOT_SECTION'):
                in_depot_section = True
                continue
            elif line.startswith('EOF'):
                break
            elif in_depot_section and line.strip() != '-1':
                return int(line.strip()) - 1  # Convert to 0-based indexing
        
        return 0  # Default to first node as depot
    
    @staticmethod
    def _extract_comment_info(comment: str) -> tuple[Optional[int], Optional[int]]:
        """Extract optimal value and number of vehicles from comment."""
        optimal_value = None
        num_vehicles = None
        opt_match = re.search(r'optimal value[:\s]*(\d+)', comment, re.IGNORECASE)
        if opt_match:
            optimal_value = int(opt_match.group(1))
        
        truck_match = re.search(r'no of trucks[:\s]*(\d+)', comment, re.IGNORECASE)
        if truck_match:
            num_vehicles = int(truck_match.group(1))
        
        return optimal_value, num_vehicles


def load_cvrp_instance(filepath: Union[str, os.PathLike]) -> CVRPInstance:
    """Load a CVRP instance from file path."""
    return CVRPLoader.load(filepath)