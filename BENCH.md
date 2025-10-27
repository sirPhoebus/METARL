  - GRU Policy                                                                                                                              
      - Path: metarl/policy/policy_gru.py                                                                                                   
      - Simple GRU head with an input encoder and action head.                                                                              
      - Methods: reset_state(), dist(), act(), bc_update_sequences(), state_dict_json(), load_state_json().                                 
      - Keeps recurrent hidden state across steps for online inference.                                                                     
  - BC Trainer (Teacher → GRU)                                                                                                              
      - Path: apps/train_bc_gru.py                                                                                                          
      - Generates teacher demos via EpciPlannerTeacher on randomized maps.                                                                  
      - Packs demos into fixed-length sequences and trains the GRU using cross-entropy.                                                     
      - Saves weights to JSON (default metarl/model_registry/gru_policy.json).                                                              
  - Strategies Comparator                                                                                                                   
      - Path: apps/compare_strategies.py                                                                                                    
      - Builds the same random environment (size/walls/keys/vision/seed) and runs:                                                          
          - Teacher (EpciPlannerTeacher)                                                                                                    
          - Runtime Mapper + stateless Policy (with the stronger live map exploration)                                                      
          - GRU Policy (loads JSON weights; falls back to random init if missing)                                                           
      - Optional Pygame render for Runtime Mapper run.                                                                                      
      - Prints per-strategy steps/reward/success, plus step deltas vs Teacher.    

(.venv) C:\zone\REPO\METARL>python apps/compare_strategies.py --size 60 --walls 0.10 --keys 1 --vision 3 --render --fps 24 --cell 10    
Random seed selected: 1297481605
Teacher:         success=True steps=119 reward=-0.18
pygame 2.6.1 (SDL 2.28.4, Python 3.11.8)
Hello from the pygame community. https://www.pygame.org/contribute.html
Runtime-Mapper:  success=True steps=613 reward=-5.12
GRU Policy:      success=True steps=136 reward=-0.35
Delta steps (RM - Teacher) = 494
Delta steps (GRU - Teacher) = 17

 Recommendations to close the remaining gap                       
                                                                   
  - More BC data/epochs:                                           
      - Try: python apps/train_bc_gru.py --episodes 200 --size 60  
      - Vision: compare --vision 2 vs 3 to measure GRU sensitivity.
      - Map size: confirm scaling at 80–100 with the same GRU.     
  - Multi‑seed summary:
      - I can add a seeds sweep (mean/median/std) to
        compare_strategies for rigorous benchmarking.
  - Optional fine‑tune:
      - Add a simple REINFORCE head with a novelty bonus (1/       
        (1+visits)) to polish the BC model 5–10% further.

  Runtime‑Mapper (optional)

  - I can add a short tabu (recent K positions) and
    direction‑deadlock flags to trim more steps (useful for sanity 
    checks; the GRU is already strong).

  Next

  - Want me to add multi‑seed evaluation and intrinsic RL
    fine‑tuning for the GRU?
  - Or extend to multi‑key KeyDoor (lock order + solvable
    generation) and repeat the comparison?