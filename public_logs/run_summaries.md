# selfloop Public Run Summaries

Sanitized summaries extracted from `logs/run_*.log`. Raw SLURM `.out`/`.err`, checkpoints, and tokenized data are not included.

`val_bpb` is the in-loop fixed random-window validation metric from `train_loop.py`. Run `eval_bpb.py` separately for full-shard bpb verification.

Rows marked `crash` are incomplete runs and are not counted as valid improvements, even if a partial checkpoint or `val_bpb` appeared in the raw log.

| log | run_id | status | val_bpb | core_score | seconds | steps | tokens_M | tok/s k | vram_mb | note |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| run_70036.log | 3598e39c | completed | 1.358636 | 0.337000 | 900.3 | 4908 | 643.2 | 714.7 | 5737.3 |  |
| run_70103.log | 16fa6c83 | completed | 1.357120 | 0.317000 | 900.8 | 4988 | 653.7 | 726.3 | 9766.1 |  |
| run_70106.log | 3c7559e7 | completed | 1.370127 | 0.327000 | 900.2 | 3541 | 928.0 | 1031.3 | 19324.5 |  |
| run_70111.log | 69cc8ece | completed | 1.353249 | 0.324000 | 900.8 | 5199 | 681.3 | 756.8 | 6802.4 |  |
| run_70993.log | 5a31c82f | completed | 1.371323 | 0.324000 | 900.3 | 5547 | 726.9 | 807.8 | 6858.1 |  |
| run_70994.log | 9f42352c | completed | 1.330775 | 0.337000 | 900.4 | 5484 | 718.7 | 798.6 | 6858.1 |  |
| run_70995.log | e0429956 | crash |  |  |  |  |  | 794.2 |  | not counted |
| run_70997.log | 9d8a68bd | completed | 1.295531 | 0.334000 | 900.4 | 5491 | 719.6 | 799.5 | 6858.1 |  |
| run_70999.log | b84856a8 | completed | 1.291231 | 0.343000 | 900.1 | 5513 | 722.5 | 803.1 | 6802.4 |  |
| run_71004.log | 19fed9e2 | crash | 1.289882 |  | 1560.4 | 5449 | 714.1 | 793.0 | 6858.1 | not counted |
| run_71055.log | d09d8511 | completed | 1.288701 | 0.328000 | 900.4 | 5669 | 742.9 | 824.9 | 6858.1 |  |
