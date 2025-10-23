# TLSeparation

Automated wood-leaf separation for terrestrial LiDAR point cloud data of individual trees.

[![Python](https://img.shields.io/badge/python-3.6+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-GPL--3.0-green.svg)](LICENSE)

## Overview

TLSeparation uses machine learning (Gaussian Mixture Models) and graph-based path detection algorithms to classify LiDAR point cloud data as either wood or leaf material. This version includes significant improvements for accuracy and robustness.

**Version**: 2.2 (Production-ready with adaptive voxel sizing)

**Key Features**:
- ✅ Adaptive voxel sizing - automatically matches point cloud density
- ✅ No grid artifacts - eliminates voxel-aligned classification patterns
- ✅ YAML configuration - 40+ configurable parameters
- ✅ Batch processing - process entire directories automatically
- ✅ Robust error handling - cascading filter fallback prevents data loss
- ✅ Production-ready - tested on real-world datasets

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/JoshuaB-L/TLSeparation.git
cd TLSeparation

# Install dependencies
pip install numpy laspy scikit-learn networkx pyyaml
```

### Basic Usage

```bash
# Process single file
python tlseparation_v2.py input.las output.asc

# Process entire directory (uses config.yaml)
python tlseparation_v2.py

# Process with custom configuration
python tlseparation_v2.py my_config.yaml
```

### Example with Provided Data

```bash
# Process the example tree
python tlseparation_v2.py "input/britz_oak_plot_1cm - Tree 102.las" "output/my_result.asc"

# Compare with provided example output
# output/test_tree_102_minimal.asc (34% wood, 66% leaf)
```

## Recent Improvements

This version includes fixes for **9 critical issues**:

1. ✅ Missing imports causing crashes
2. ✅ Empty point cloud handling
3. ✅ Graph node validation
4. ✅ Type conversion errors
5. ✅ Continuity filter failures
6. ✅ Empty point cloud warnings in path filtering
7. ✅ Grid pattern artifacts (adaptive voxel sizing)
8. ✅ Leaf over-classification (conservative anti-aliasing)
9. ✅ Geometric filter grid artifacts (minimal anti-aliasing)

**Result**: High-accuracy wood-leaf separation (typically 30-40% wood, 60-70% leaf for deciduous trees) without grid artifacts.

See `FIXES.md` for complete technical details.

## Configuration

### Default Configuration (config.yaml)

```yaml
io:
  input_path: "input/"
  output_dir: "output/"
  file_pattern: "*.las"

classification:
  knn_list: [60, 80, 120, 170, 230]  # Adjust based on point density

voxelization:
  voxel_size_multiplier: 0.5  # Adaptive voxel sizing

trunk_detection:
  base_height: 0.2  # Fraction of tree height for base detection

filtering:
  enable_continuity_filter: true
```

See `CONFIG_README.md` for complete parameter documentation.

### Quick Configuration Guide

**High-density point clouds (< 0.5cm spacing):**
```yaml
classification:
  knn_list: [80, 100, 150, 200, 280]
```

**Low-density point clouds (> 2cm spacing):**
```yaml
classification:
  knn_list: [40, 60, 90, 120, 180]
```

See `QUICK_START.md` for more configuration examples.

## Output Format

Output files are in ASC format with the following columns:

```
X Y Z Classification PCA_ID Tree_ID
2.187750 56.580750 -2.166500 2 123 123
2.191000 56.583750 -2.160000 2 123 123
2.274000 56.539000 -1.990750 1 123 123
```

**Classification codes:**
- `1` = Leaf
- `2` = Wood

## Algorithm Overview

### Core Pipeline

1. **Preprocessing**: Load LAS file, remove duplicates, calculate point density
2. **Trunk Detection**: Adaptive voxel-based path detection from tree base
3. **GMM Classification**: Multi-scale k-NN feature extraction + Gaussian Mixture Models
4. **Filtering**: Plane, feature, and cluster filters with cascading fallback
5. **Refinement**: Optional continuity filter to close gaps
6. **Output**: ASC file with wood/leaf classification

### Key Innovations

**Adaptive Voxel Sizing**:
- Automatically calculates voxel size as 0.5× average point spacing
- Eliminates grid artifacts from hardcoded voxel sizes
- Works across varying point cloud densities

**Minimal Anti-Aliasing**:
- Conservative expansion (0.25× voxel size effective)
- Only fills immediate voxel gaps
- Prevents over-classification without creating grid patterns

**Cascading Filter Fallback**:
- Progressively relaxes filter criteria if all points eliminated
- Prevents data loss from overly aggressive filtering
- Maintains classification quality

## Performance

**Tree 102 Example (463,930 points):**
- Processing time: ~4-5 minutes
- Memory usage: ~500 MB
- Wood classification: 157,077 points (34%)
- Leaf classification: 306,853 points (66%)
- Grid artifacts: None ✓

## Validation

### Visual Inspection

✓ Trunk should be solid red (wood) without blue (leaf) gaps
✓ Main branches should be continuous red
✓ Leaf clusters should be predominantly blue
✓ NO grid patterns on trunk/branches
✓ Smooth wood-leaf transitions

<img width="376" height="786" alt="image" src="https://github.com/user-attachments/assets/3532b4be-3cb0-4ade-a0d4-a43143aaa345" />

### Quantitative Checks

**Expected ranges for deciduous trees:**
- Wood: 20-40%
- Leaf: 60-80%

**Check your results:**
```bash
awk '{print $4}' output.asc | sort | uniq -c
# Should show:
#  XXXXXX 1    <- Leaf points
#  XXXXXX 2    <- Wood points
```

## Documentation

- **README.md** (this file) - Quick start and overview
- **QUICK_START.md** - Quick reference with common scenarios
- **CONFIG_README.md** - Complete configuration parameter guide
- **FIXES.md** - Documentation of all 9 bug fixes and improvements

## Troubleshooting

### Grid Artifacts Visible

**Check**: Ensure adaptive voxel sizing is active
```bash
grep "calculated adaptive voxel size" logfile.txt
```

### Too Much Wood (> 50%)

**Solution**: Check if aggressive settings are enabled in config.yaml

### Too Little Wood (< 15%)

**Solution**: Adjust k-NN values in config.yaml based on point density

### Processing Too Slow

**Solution**: Disable continuity filter in config.yaml
```yaml
filtering:
  enable_continuity_filter: false
```

## Dependencies

- Python 3.6+
- numpy
- laspy
- scikit-learn
- networkx
- pyyaml

## License

GPL-3.0 License

## Citation

If you use this software in your research, please cite:

```
Vicari, M.B., et al. (2019). Leaf and wood classification framework for terrestrial LiDAR point clouds.
Methods in Ecology and Evolution.
```

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## Acknowledgments

- Original TLSeparation algorithm by Matheus Boni Vicari
- Improvements and bug fixes (2025) including adaptive voxel sizing and grid artifact elimination

## Contact

For questions or issues, please open an issue on GitHub:
https://github.com/JoshuaB-L/TLSeparation/issues

---

**Status**: Production-ready ✓
**Last Updated**: 2025-10-23
**Version**: 2.2

