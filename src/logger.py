from __future__ import annotations
import os
import csv
from typing import Dict, List


class MetricsLogger:
    """Simple CSV logger for training metrics."""
    
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.metrics: List[Dict[str, float]] = []
        self.initialized = False
    
    def log(self, metrics: Dict[str, float]):
        """Log a dictionary of metrics."""
        self.metrics.append(metrics)
        
        # Write to CSV
        mode = 'a' if self.initialized else 'w'
        with open(self.log_path, mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=metrics.keys())
            if not self.initialized:
                writer.writeheader()
                self.initialized = True
            writer.writerow(metrics)
    
    def get_best_metric(self, metric_name: str, mode: str = 'min') -> float:
        """Get best value of a specific metric."""
        if not self.metrics:
            return float('inf') if mode == 'min' else float('-inf')
        
        values = [m[metric_name] for m in self.metrics if metric_name in m]
        if not values:
            return float('inf') if mode == 'min' else float('-inf')
        
        return min(values) if mode == 'min' else max(values)
