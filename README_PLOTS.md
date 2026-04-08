# Military Vehicle Classification - Publication Quality Plots

This project contains improved plotting functions for generating high-quality figures suitable for IEEE research papers and academic publications.

## What's New

### High-Quality Plot Generation

The `generate_publication_plots.py` script provides publication-ready visualizations with the following improvements:

#### Key Features:
- **High DPI**: All plots saved at 300 DPI for crisp printing
- **Vector Format**: PDF files for scalable, publication-quality graphics
- **Improved Typography**: Larger fonts, serif fonts (Times New Roman), better readability
- **Professional Styling**: Enhanced colors, grid lines, legends, and layout
- **IEEE Compatible**: Suitable for research paper submissions

#### Generated Files:
- `custom_cnn_confusion_matrix.pdf/png` - Custom CNN confusion matrix
- `mobilenetv2_confusion_matrix.pdf/png` - MobileNetV2 confusion matrix
- `model_comparison.pdf/png` - Model performance comparison

### Updated Training Scripts

Both `train_classifier.py` and `train_mobilenetv2.py` now use the high-quality plotting functions for:
- Training accuracy/loss curves
- Confusion matrices
- Better visualization during training

## Usage

### Generate Plots from Saved Models (Recommended)
```bash
python generate_publication_plots.py
```

This will:
1. Load your trained models
2. Evaluate them on test data
3. Generate high-quality confusion matrices
4. Create model comparison plots

### Training with High-Quality Plots
Run the training scripts as usual:
```bash
python train_classifier.py
python train_mobilenetv2.py
```

The plots will now be generated with publication quality automatically.

## Plot Specifications

### Resolution & Format
- **DPI**: 300 (print quality)
- **Formats**: PDF (vector) + PNG (raster)
- **Figure Size**: Optimized for readability

### Typography
- **Font Family**: Serif (Times New Roman)
- **Base Font Size**: 12pt
- **Title Size**: 16-18pt
- **Label Size**: 14pt

### Colors
- Professional color palette
- High contrast for accessibility
- Colorblind-friendly options

## File Structure

```
MilitaryEdgeProject02/
├── generate_publication_plots.py    # High-quality plotting script
├── train_classifier.py              # Updated training script
├── train_mobilenetv2.py            # Updated training script
├── custom_cnn_confusion_matrix.pdf  # Generated plots
├── custom_cnn_confusion_matrix.png
├── mobilenetv2_confusion_matrix.pdf
├── mobilenetv2_confusion_matrix.png
├── model_comparison.pdf
├── model_comparison.png
└── dataset/                         # Your training data
```

## Requirements

Same as original project:
- tensorflow
- numpy
- matplotlib
- seaborn
- scikit-learn
- pillow

## Model Performance

Current results from evaluation:
- **Custom CNN**: 43.93% test accuracy
- **MobileNetV2**: 8.89% test accuracy (may need retraining)

## Tips for Research Papers

1. **Use PDF files** for vector graphics in LaTeX documents
2. **PNG files** are good backups with high DPI
3. **Font consistency**: All plots use Times New Roman for IEEE compatibility
4. **Color printing**: Plots designed to work in both color and grayscale
5. **Figure captions**: Include detailed descriptions of what each plot shows

## Troubleshooting

If plots appear blurry:
1. Use the PDF versions for vector graphics
2. Ensure your PDF viewer is set to high quality rendering
3. For raster images, the PNG files are at 300 DPI

If fonts don't match your document:
1. The plots use standard fonts that should embed properly
2. Check your LaTeX/pdfLaTeX font settings

## Next Steps

1. Retrain models if needed for better performance
2. Customize plot colors/styles in `generate_publication_plots.py`
3. Add additional evaluation metrics plots
4. Generate ROC curves or precision-recall curves for more analysis