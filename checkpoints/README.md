# Checkpoints

| File | What it is |
|---|---|
| `labram-base.pth` | Official LaBraM-Base pre-trained weights (keys carry the `student.` prefix). `02_finetune.py` loads it (qkv_bias=False + electrode embedding: 219 of 223 tensors; the rest are fc_norm and the classification head). |

Fine-tuned models are stored in `runs/<run>/checkpoint-best.pth`. Each checkpoint stores its own arguments
(normalization, split_key, channels), its train/val subjects and the git commit of the code;
scripts `03`–`08` read these from the checkpoint and refuse to evaluate on training subjects.
