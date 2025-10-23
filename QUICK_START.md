# TLSeparation Quick Start Guide

## Installation

```bash
# Ensure PyYAML is installed
pip install pyyaml
```

---

## Three Ways to Use TLSeparation

### 1️⃣ Process Directory (Recommended)

```bash
python tlseparation_v2.py
```

**What happens:**
- Reads settings from `config.yaml`
- Finds all `.las` files in input directory
- Processes each file automatically
- Saves `.asc` files to output directory
- Shows progress and summary

**Example output:**
```
INFO - Found 5 file(s) to process
INFO - [1/5] Processing tree_001.las
INFO - [1/5] Successfully processed tree_001.las
INFO - [2/5] Processing tree_002.las
...
INFO - Successfully processed: 5 file(s)
```

---

### 2️⃣ Process Single File

```bash
python tlseparation_v2.py input.las output.asc
```

**Backwards compatible with original script!**

---

### 3️⃣ Use Custom Configuration

```bash
python tlseparation_v2.py my_config.yaml
```

---

## Configuration Cheat Sheet

### Edit `config.yaml`

```yaml
# Input/Output
io:
  input_path: "input/"      # Directory or single file
  output_dir: "output/"     # Where to save results
  file_pattern: "*.las"     # Which files to process

# Point Density Adjustment
classification:
  knn_list: [60, 80, 120, 170, 230]  # Increase for dense clouds
                                      # Decrease for sparse clouds

# Trunk Detection
trunk_detection:
  base_height: 0.2          # Fraction of tree height (0.0-1.0)

# Filter Control
filtering:
  enable_continuity_filter: true     # true/false

# Batch Processing
processing:
  skip_existing: false      # Skip files that already have output
  continue_on_error: true   # Keep going if one file fails
```

---

## Common Scenarios

### Process All Files in Directory

```yaml
# config.yaml
io:
  input_path: "data/trees/"
  output_dir: "results/"
```

```bash
python tlseparation_v2.py
```

---

### Process Only Specific Trees

```yaml
# config.yaml
io:
  input_path: "data/"
  file_pattern: "*Oak*.las"  # Only Oak trees
```

```bash
python tlseparation_v2.py
```

---

### Resume Interrupted Processing

```yaml
# config.yaml
processing:
  skip_existing: true  # Skip files that are already done
```

```bash
python tlseparation_v2.py
```

---

### High-Density Point Clouds (< 0.5cm)

```yaml
# config.yaml
voxelization:
  voxel_size_multiplier: 1.2

classification:
  knn_list: [80, 100, 150, 200, 280]
```

---

### Low-Density Point Clouds (> 2cm)

```yaml
# config.yaml
voxelization:
  voxel_size_multiplier: 2.0

classification:
  knn_list: [40, 60, 90, 120, 180]
```

---

### Fast Processing (Lower Quality)

```yaml
# config.yaml
classification:
  knn_list: [40, 60, 80, 100, 120]

filtering:
  enable_continuity_filter: false
```

---

### Maximum Quality (Slower)

```yaml
# config.yaml
voxelization:
  voxel_size_multiplier: 1.2

trunk_detection:
  knn: 100

classification:
  knn_list: [80, 100, 150, 200, 280, 350]
  class_prob_threshold: 0.97

filtering:
  enable_continuity_filter: true
```

---

## Output Format

Each input file `Tree_123.las` produces `Tree_123.asc`:

```
X Y Z Classification PCA_ID Tree_ID
2.187750 56.580750 -2.166500 2 123 123
2.191000 56.583750 -2.160000 2 123 123
2.274000 56.539000 -1.990750 1 123 123
...
```

**Classification codes:**
- `1` = Leaf
- `2` = Wood

---

## Troubleshooting

### Memory Errors

```yaml
io:
  chunk_size: 500000  # Reduce from 1000000
```

### Too Much Leaf in Trunk

```yaml
trunk_detection:
  base_height: 0.3     # Increase from 0.2
  k_retrace: 30        # Increase from 20
```

### Processing Too Slow

```yaml
filtering:
  enable_continuity_filter: false
```

### Want More Debug Info

```yaml
logging:
  level: "DEBUG"
```

---

## File Organization

```
your_project/
├── config.yaml                    # Configuration file
├── tlseparation_v2.py            # Main script
├── input/                         # Input .las files
│   ├── tree_001.las
│   ├── tree_002.las
│   └── tree_003.las
└── output/                        # Output .asc files
    ├── tree_001.asc
    ├── tree_002.asc
    └── tree_003.asc
```

---

## Default Parameters

If `config.yaml` is missing, these defaults are used:

- **Chunk size:** 1,000,000 points
- **Voxel multiplier:** 1.5
- **Base height:** 20% of tree height
- **KNN list:** [60, 80, 120, 170, 230]
- **GMM classes:** 4
- **Probability threshold:** 0.95
- **Continuity filter:** Enabled

---

## Getting Help

### Validate Config File

```bash
python -c "import yaml; print(yaml.safe_load(open('config.yaml')))"
```

### Check Script Version

```bash
python tlseparation_v2.py --help
```

### Read Documentation

- `CONFIG_README.md` - Full configuration guide
- `REFACTORING_SUMMARY.md` - Overview of changes
- `FIXES.md` - Bug fixes documentation

---

## Examples

### Example 1: Process 100 Trees

```bash
# 1. Put all .las files in input/ directory
# 2. Edit config.yaml:
#    io:
#      input_path: "input/"
#      output_dir: "output/"
# 3. Run:
python tlseparation_v2.py
```

### Example 2: Different Settings Per Species

```bash
# Create species-specific configs
python tlseparation_v2.py oak_config.yaml
python tlseparation_v2.py pine_config.yaml
```

### Example 3: Test Single Tree First

```bash
# Test with one file
python tlseparation_v2.py input/test_tree.las output/test_tree.asc

# If it looks good, process all
python tlseparation_v2.py
```

---

## Performance Expectations

**Single tree (100,000 points):**
- Processing time: ~30-60 seconds
- Memory usage: ~500 MB
- Output size: ~3-5 MB

**Batch (100 trees):**
- Processing time: ~1-2 hours
- Sequential processing (one at a time)
- Can be interrupted and resumed

---

## Success Criteria

✅ **Good classification if:**
- Wood points: 20-40% of total (typical for deciduous trees)
- No warning about "Reverting to pre-filter state"
- Trunk is classified as wood
- Branches maintain connectivity

❌ **Review if:**
- Wood < 10% or > 60%
- Many "Reverting" warnings
- Trunk classified as leaf
- Disconnected branch segments

---

## Next Steps

1. ✅ Test with one file
2. ✅ Review output visually
3. ✅ Adjust config if needed
4. ✅ Process full dataset
5. ✅ Save config for future use

---

**Ready to process your data!** 🌳
