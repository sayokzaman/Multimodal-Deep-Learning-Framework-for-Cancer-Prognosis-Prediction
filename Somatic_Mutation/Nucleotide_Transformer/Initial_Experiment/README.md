# Nucleotide Transformer - Initial Experiment

## Dataset
- Patients: 1073
- Survival-matched patients: 1072
- Somatic mutation genes: 100
- Mutation sparsity: 96.24%

## Methodology
- Frozen pretrained Nucleotide Transformer.
- Reference DNA sequence embeddings.
- Mean centering and L2 normalization.
- Binary mutation-weighted patient embeddings.
- 128-dimensional trainable projection.
- Cox survival prediction head.
- Stratified 70/15/15 dataset split.
- Early stopping with patience 15.

## Initial Results

| Metric | Value |
|---|---:|
| Best epoch | 4 |
| Stopping epoch | 19 |
| Best validation loss | 4.166124 |
| Epoch 15 training C-index | 0.7575 |
| Epoch 15 validation C-index | 0.4212 |
| Epoch 15 generalization gap | 0.3363 |
| Overfitting | Detected |
| Training time | 1.01 seconds |

## Limitations
- Limited training patients and survival events.
- High mutation sparsity.
- High model complexity.
- Reference DNA instead of patient-specific DNA.
- Poor validation discrimination.

## Conclusion
The initial experiment showed substantial overfitting.
Further architecture optimization is required.

Final test C-index and Silhouette Score are not yet
confirmed in this summary.
