# TLSeparation Configuration Guide

This guide explains how to use the new YAML-based configuration system and directory processing features in `tlseparation_v2.py`.

## Quick Start

### 1. Using Default Configuration

Process all `.las` files in the `input/` directory:

```bash
python tlseparation_v2.py
```

This will:
- Load settings from `config.yaml`
- Process all `.las` files in the directory specified in the config
- Save `.asc` output files to the output directory

### 2. Using Custom Configuration

Create your own config file and use it:

```bash
python tlseparation_v2.py my_custom_config.yaml
```

### 3. Backwards Compatibility (Single File)

Process a single file without config:

```bash
python tlseparation_v2.py input.las output.asc
```

---

## Configuration File Structure

The `config.yaml` file is organized into logical sections:

### I/O Configuration

```yaml
io:
  input_path: "input/"          # Directory or single .las file
  output_dir: "output/"          # Output directory for .asc files
  file_pattern: "*.las"          # Glob pattern for directory processing
  chunk_size: 1000000            # Points per chunk when reading files
```

**Input path options:**
- Directory: `"input/"` - processes all matching files
- Single file: `"input/tree_001.las"` - processes one file
- Pattern matching: Use `file_pattern` to filter files (e.g., `"*Tree*.las"`)

**Memory management:**
- Reduce `chunk_size` if you encounter memory errors
- Increase `chunk_size` for faster processing on high-memory systems

---

### Voxelization Parameters

```yaml
voxelization:
  voxel_size_multiplier: 1.5     # Multiplier for auto-calculated voxel size
  sample_size: 1000000            # Sample size for density calculation
```

**How voxel size is calculated:**
```
voxel_size = avg_nearest_neighbor_distance × voxel_size_multiplier
```

**Tuning guidelines:**
- **Increase multiplier (e.g., 2.0)** for coarse point clouds or faster processing
- **Decrease multiplier (e.g., 1.2)** for fine point clouds or better detail
- Default `1.5` works well for most TLS data at 1cm resolution

---

### Trunk Detection Parameters

```yaml
trunk_detection:
  base_height: 0.2               # Fraction of tree height (0.0-1.0)
  k_retrace: 20                  # Path retrace steps
  knn: 50                        # Nearest neighbors for path detection
  nbrs_threshold_multiplier: 3.0 # Search radius multiplier
```

**Base height:**
- `0.2` = bottom 20% of tree is classified as trunk base
- Increase for shorter trees or pronounced buttressing
- Decrease if base is over-classified

**Path detection:**
- `k_retrace`: Higher values detect more of the trunk but may include branches
- `knn`: Higher values improve connectivity but increase computation time

---

### Classification Parameters

```yaml
classification:
  knn_list: [60, 80, 120, 170, 230]  # Multi-scale k-NN values
  gmm_nclasses: 4                     # Gaussian Mixture Model classes
  class_prob_threshold: 0.95          # Probability threshold (0.0-1.0)
```

**knn_list:**
- These values determine neighborhood sizes for feature extraction
- **For high-density clouds** (< 0.5cm spacing): Increase all values by 20-50%
- **For low-density clouds** (> 2cm spacing): Decrease all values by 20-50%

**class_prob_threshold:**
- Higher values (0.95-0.99): More conservative, fewer misclassifications
- Lower values (0.80-0.90): More inclusive, captures more wood but may include noise

---

### Filtering Parameters

```yaml
filtering:
  enable_continuity_filter: true      # Enable/disable continuity filter
  continuity_filter_radius: null      # Fixed radius (null = auto-calculate)
  cf_radius_multiplier: 3.0           # Auto-calc multiplier

  graph:
    kpairs: 3                         # Edges per node in graph
    knn: 100                          # Neighbors for graph construction
    nbrs_threshold_step: 0.02         # Connectivity step size
```

**Continuity filter:**
- Fills gaps in wood classification by expanding connected components
- **Disable** (`false`) if processing time is critical or classifications are already good
- **Enable** (`true`) for better connectivity, especially in complex branch structures

**Graph parameters:**
- Usually don't need adjustment
- Increase `knn` if filter produces disconnected components
- Decrease `knn` to speed up processing

---

### Quality Control Parameters

```yaml
quality_control:
  enable_sanity_check: true      # Enable automatic quality checks
  max_wood_reduction: 0.9        # Maximum acceptable wood point loss (0.0-1.0)
  min_wood_points: 100           # Minimum acceptable wood points
```

**Sanity check:**
- Automatically reverts filter if it destroys classification
- If filter reduces wood by more than 90%, it reverts to pre-filter state
- **Keep enabled** unless you want to see raw filter output for debugging

---

### Logging Configuration

```yaml
logging:
  level: "INFO"                  # DEBUG, INFO, WARNING, ERROR, CRITICAL
  format: "%(asctime)s - %(levelname)s - %(message)s"
  verbose: true                  # Verbose output from algorithms
```

**Log levels:**
- `DEBUG`: Maximum detail, very verbose
- `INFO`: Standard processing information (recommended)
- `WARNING`: Only warnings and errors
- `ERROR`: Only errors

---

### Processing Options

```yaml
processing:
  num_workers: 1                 # Parallel workers (future feature)
  skip_existing: false           # Skip files with existing output
  continue_on_error: true        # Continue if one file fails
```

**skip_existing:**
- `true`: Skip files if output already exists (useful for resuming interrupted processing)
- `false`: Always reprocess all files

**continue_on_error:**
- `true`: Continue processing remaining files if one fails
- `false`: Stop immediately on first error

---

## Example Configurations

### High-Density Point Cloud (< 0.5cm spacing)

```yaml
voxelization:
  voxel_size_multiplier: 1.2

classification:
  knn_list: [80, 100, 150, 200, 280]
```

### Low-Density Point Cloud (> 2cm spacing)

```yaml
voxelization:
  voxel_size_multiplier: 2.0

classification:
  knn_list: [40, 60, 90, 120, 180]
```

### Fast Processing (Lower Accuracy)

```yaml
trunk_detection:
  knn: 30

classification:
  knn_list: [40, 60, 80, 100, 120]

filtering:
  enable_continuity_filter: false
```

### Maximum Quality (Slower)

```yaml
voxelization:
  voxel_size_multiplier: 1.2

trunk_detection:
  knn: 100

classification:
  knn_list: [80, 100, 150, 200, 280, 350]
  class_prob_threshold: 0.97

filtering:
  enable_continuity_filter: true
  graph:
    knn: 150
```

---

## Directory Processing Examples

### Process All Files in a Directory

```bash
# config.yaml:
# io:
#   input_path: "input/"
#   output_dir: "output/"

python tlseparation_v2.py
```

### Process Specific File Pattern

```bash
# config.yaml:
# io:
#   input_path: "data/trees/"
#   file_pattern: "*Oak*.las"

python tlseparation_v2.py
```

### Resume Interrupted Processing

```bash
# config.yaml:
# processing:
#   skip_existing: true

python tlseparation_v2.py
```

---

## Output

For each input file `Tree_123.las`, the script creates:
- Output file: `Tree_123.asc`
- Format: `X Y Z Classification PCA_ID Tree_ID`
- Classification: `1` = leaf, `2` = wood

**Example output:**
```
X Y Z Classification PCA_ID Tree_ID
2.187750 56.580750 -2.166500 2 123 123
2.191000 56.583750 -2.160000 2 123 123
2.274000 56.539000 -1.990750 1 123 123
...
```

---

## Troubleshooting

### Memory Issues

**Problem:** Script crashes with memory error

**Solutions:**
1. Reduce chunk size:
   ```yaml
   io:
     chunk_size: 500000
   ```

2. Reduce sample size:
   ```yaml
   voxelization:
     sample_size: 500000
   ```

### Poor Wood Classification

**Problem:** Too little wood detected or too much leaf in trunk

**Solutions:**
1. Check trunk detection:
   ```yaml
   trunk_detection:
     base_height: 0.3  # Increase base capture
     k_retrace: 30     # Detect more trunk
   ```

2. Adjust classification threshold:
   ```yaml
   classification:
     class_prob_threshold: 0.90  # Be more inclusive
   ```

### Slow Processing

**Problem:** Processing takes too long

**Solutions:**
1. Disable continuity filter:
   ```yaml
   filtering:
     enable_continuity_filter: false
   ```

2. Reduce k-NN values:
   ```yaml
   classification:
     knn_list: [40, 60, 80, 100, 120]
   ```

3. Increase voxel size:
   ```yaml
   voxelization:
     voxel_size_multiplier: 2.0
   ```

### Filter Destroying Classification

**Problem:** Logs show "Reverting to pre-filter state"

**Solution:** This is normal! The sanity check is protecting your results. The filter detected poor graph connectivity and automatically reverted. You can:

1. Disable the filter if it consistently fails:
   ```yaml
   filtering:
     enable_continuity_filter: false
   ```

2. Or disable the sanity check to see raw output:
   ```yaml
   quality_control:
     enable_sanity_check: false
   ```

---

## Migration from Original Script

The new script is backwards compatible:

```bash
# Old way (still works):
python tlseparation.py input.las output.asc

# New way (backwards compatible):
python tlseparation_v2.py input.las output.asc

# New way (directory processing):
python tlseparation_v2.py
```

**Key improvements:**
- ✓ All parameters configurable via YAML
- ✓ Directory processing
- ✓ Better error handling
- ✓ Skip existing files
- ✓ Batch processing with progress reporting
- ✓ Type hints and better documentation

---

## Configuration File Validation

To check if your config file is valid:

```bash
python -c "import yaml; print(yaml.safe_load(open('config.yaml')))"
```

This will show parse errors if your YAML syntax is incorrect.
