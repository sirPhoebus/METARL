 python apps/train_bc_gru.py --episodes 50 --size 60 --walls 0.10 --keys 1 --vision 2 --epochs 8 --seq-len 32 --batch 32 --success-only --solvable --draw-head --draw-size 16 --draw-weight 0.1 --ca3-units 64 --ca3-sparsity 0.025 

 python apps/train_bc_gru.py --episodes 200 --size 60 --walls 0.15 --keys 3 --vision 3 --epochs 12 --seq-len 48 --batch 64 --success-only --solvable --draw-head --draw-size 16 --draw-weight 0.1 --ca3-units 96 --ca3-sparsity 0.025 --out metarl/model_registry/gru_k3.json

 python apps/compare_strategies.py --size 60 --walls 0.12 --keys 3 --vision 4 --max-steps 3000 --gru-deterministic --log-every 200 --gru metarl/model_registry/gru_k3.json

python apps/compare_strategies.py --size 60 --walls 0.12 --keys 3 --vision 4 --max-steps 3000 --gru metarl/model_registry/gru_k3.json --gru-mapper --mapper-beta 0.7 --mapper-anti 0.5 --gru-deterministic --log-every 200


  - Retrain with curriculum + capacity + new features              
      - python apps/train_bc_gru.py --episodes 500 --size 60       
        --walls 0.12 --keys 3 --keys-mix 1,2,3 --vision 4 --epochs 
        18 --seq-len 96 --batch 64 --hidden 128 --success-only     
        --solvable --draw-head --draw-size 16 --draw-weight        
        0.1 --ca3-units 96 --ca3-sparsity 0.025 --out metarl/      
        model_registry/gru_k3_mix.json                             
  - Evaluate with lower fusion weight to let GRU lead              
      - python apps/compare_strategies.py ... --gru metarl/        
        model_registry/gru_k3_mix.json --gru-mapper --mapper-beta  
        0.4 --mapper-anti 0.5 --gru-deterministic --log-every 200  
  - If still sticky, bump episodes to 800 and keep seq_len=96.