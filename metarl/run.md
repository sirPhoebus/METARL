  - Train across sizes 4..8:
     python -m metarl.main --episodes 300 --start-level 0 --grid-size-range 4:8 --no-vllm--policy-mlp 64 
  - Then re-run the tests:
      - python -u scripts/test_generalization.py

      python -u -m metarl.main --episodes 120 --start-level 0 --randomize-config always
  │ --grid-size-range 4:8 --keydoor-size-range 5:8 --include-corridor-config --force-corridor-episodes 10 --resample-interval 2
  │ --keydoor-wall-density-range 0.00:0.18 --bc-steps 60 --no-vllm

