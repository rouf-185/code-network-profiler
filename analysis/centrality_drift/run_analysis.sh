#!/bin/bash
# Run centrality analysis

echo "=========================================="
echo "Running Centrality Drift Analysis"
echo "=========================================="

# Test setup
echo ""
echo "1. Testing setup..."
python3 test_setup.py

echo ""
echo "2. Running centrality analysis..."
python3 analyze_centrality.py

echo ""
echo "3. Creating figures directory..."
mkdir -p figures

echo ""
echo "4. Generating visualizations..."
python3 generate_visualizations.py

echo ""
echo "=========================================="
echo "Analysis complete!"
echo "=========================================="

