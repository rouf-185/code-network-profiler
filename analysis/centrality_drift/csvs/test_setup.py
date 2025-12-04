#!/usr/bin/env python3
"""Quick test to verify setup"""
import sys
import os

print("Python version:", sys.version)
print("Current directory:", os.getcwd())

# Check if dataset files exist
data_dir = "../../dataset"
files = ['classes_1_7.csv', 'classes_1_8.csv', 'edges_1_7.csv', 'edges_1_8.csv']
for f in files:
    path = os.path.join(data_dir, f)
    exists = os.path.exists(path)
    print(f"{f}: {'✓' if exists else '✗'}")

# Check imports
try:
    import pandas as pd
    print("✓ pandas available")
except:
    print("✗ pandas not available")

try:
    import numpy as np
    print("✓ numpy available")
except:
    print("✗ numpy not available")

try:
    import networkx as nx
    print("✓ networkx available")
except:
    print("✗ networkx not available (will use basic implementations)")

print("\nSetup check complete!")

