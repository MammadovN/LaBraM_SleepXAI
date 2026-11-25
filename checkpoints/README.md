# Checkpoints

| Fayl | Nədir |
|---|---|
| `labram-base.pth` | Rəsmi LaBraM-Base pretrained çəkiləri (açarlar `student.` prefiksi ilə). `02_finetune.py` bunu yükləyir (qkv_bias=False + elektrod embedding: 223 tensorun 219-u; qalanlar fc_norm və təsnifat başlığıdır). |

Fine-tune olunmuş modellər `runs/<run>/checkpoint-best.pth`-dədir. Hər checkpoint öz arqumentlərini
(normalization, split_key, kanallar), train/val subyektlərini və kodun git commit-ini saxlayır;
`03`–`08` skriptləri bunları checkpoint-dən oxuyur və təlim subyektləri üzərində qiymətləndirməni dayandırır.
