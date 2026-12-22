# The PyTorch Ascend path

- torch: 2.10.0+cpu
- torch_npu: 2.10.0.post4
- N = 262144, 20 timed runs

| device | median (us) | sd (us) | output device | error |
|---|---|---|---|---|
| npu:0 | 394.79 | 75.47 | npu:0 | - |
| cpu | 10931.02 | 811.35 | cpu | - |
