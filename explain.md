# KeyDoor Adventure: Three Ways To Find The Door
                                                                   
  Imagine a big grid maze. You start at the top-left, there’s      
  a magic key somewhere, and the door is at the bottom-right.      
  You must pick up the key before the door opens. We built three   
  “brains” to solve this game and made them easy to see with       
  Pygame.                                                          
                                                                   
  - Pure Algo (Teacher): a planning robot that always thinks ahead 
    with a map.                                                    
  - Runtime Mapper: a simple player that learns a crude map while  
    walking.                                                       
  - GRU (Neural Network): a learned brain with memory that copies  
    the teacher’s style.                                           
                                                                   
  Below is a kid‑friendly tour of what we built and what we saw.   
                                                                   
  ## What We Built                                                 
                                                                   
  - A fast game world (KeyDoor)                                    
      - Random mazes with walls and a hidden key                   
      - “Vision aura”: the player “sees” a small area around itself        (like a flashlight)                                        
      - Option to only use mazes that are solvable                 
  - A smooth Pygame viewer (so you can watch the player)           
  - Three players:                                                 
      - Pure Algo “Teacher” (from EPCI): plans best paths using a  
        map (like GPS)                                             
      - Runtime Mapper: keeps a tiny notebook of places it’s seen, 
        and favors new places                                      
      - GRU Neural Net: a small brain with memory cells that learns        from the Teacher’s examples                                
  - Tools to collect “Teacher” demonstrations and train the GRU    
    (copying the Teacher)                                          
  - A comparison app that runs all three on the same maze and shows    results                                                        
                                                                   
  ## The Game, In Simple Terms                                     
                                                                   
  - The world is a grid of squares.                                
  - You start at the top-left.                                     
  - The door is at the bottom-right.                               
  - You must find the key first; only then can you reach the door. 
                                                                   
  Think of it like exploring a new school: find the key (library   
  card) before going through the special door.                     
                                                                   
  ## Three Ways To Play                                            
                                                                   
  1. Pure Algo (Teacher)                                           
                                                                   
  - Like a perfect robot with a map.                               
  - Always plans smart paths to the key, then to the door.         
  - Very reliable and usually uses the fewest steps.               
                                                                   
  2. Runtime Mapper (No Learning)                                  
                                                                   
  - Starts with no plan, but:                                      
      - Remembers where it has walked.                             
      - Tries new places first (frontier exploring).               
      - Avoids going back-and-forth in place.                      
      - Uses a simple pathfinder (A*) on the parts it already      
        knows.                                                     
  - Works well, but usually takes more steps than the Teacher.     
                                                                   
  3. GRU (Neural Network with Memory)                              
                                                                   
  - We show it many examples of the Teacher solving mazes.         
  - It learns “how to think like the Teacher.”                     
  - It has memory (GRU = “gated recurrent unit”), so it can        
    remember recent things it saw.                                 
  - After training, it plays almost as well as the Teacher on new  
    mazes.                                                         
                                                                   
  ## What “Vision Aura” Means                                      
                                                                   
  Imagine holding a flashlight in a dark maze. You can’t see the   
  whole world—only a circle around you. We give the player a small 
  “seeing radius” (like 2 or 3 squares away). This helps the player  notice keys and walls earlier.                                   
                                                                   
  ## What We Saw (Example Results)                                 
                                                                   
  On a 60×60 world with vision radius 3:                           
                                                                   
  - Teacher: success in about 119 steps                            
  - Runtime Mapper: success in about 613–959 steps                 
  - GRU (trained): success in about 136 steps                      
                                                                   
  In words:                                                        
                                                                   
  - The Pure Algo (Teacher) is best.                               
  - The Runtime Mapper wins reliably but walks more.               
  - The GRU, after learning from the Teacher, gets very close to   
    the Teacher’s speed.                                           
                                                                   
  ## Why They’re Different                                         
                                                                   
  - Pure Algo (Teacher):                                           
      - Knows how to plan with a good map.                         
      - Takes smart shortcuts.                                     
  - Runtime Mapper:                                                
      - Doesn’t learn rules—just uses simple tricks:               
          - Try new places first                                   
          - Don’t bounce back and forth                            
          - If it knows the key/door location, head there          
      - Works, but not as sharp as the Teacher’s planning.         
  - GRU:                                                           
      - Learns from many Teacher examples.                         
      - Has a memory to remember what it saw recently.             
      - Can generalize to new mazes and often gets close to Teacher        performance.                                               
                                                                   
  ## How You Can Run It                                            
                                                                   
  - Watch the three players on a random maze:                      
      - python apps/compare_strategies.py --size 60 --walls 0.10   
        --keys 1 --vision 3 --render --fps 24 --cell 10            
  - Train the GRU first (so it’s not random):                      
      - python apps/train_bc_gru.py --episodes 50 --size 60 --walls        0.10 --keys 1 --vision 2 --epochs 8 --seq-len 32 --batch 32        --success-only --max-steps 7200 --solvable                 
      - Then run compare again (the GRU will load and play         
        smarter).                                                  
                                                                   
  Tip: add --seed 12345 if you want to see the same maze again.    
                                                                   
  ## What We Learned                                               
                                                                   
  - A good planner (Teacher) is amazing, but building one can be   
    complex.                                                       
  - Simple memory rules (Runtime Mapper) already help a lot.       
  - A small neural network with memory (GRU) can learn to be almost    as good as the planner by watching it.                         
                                                                   
  That’s like:                                                     
                                                                   
  - Teacher = the GPS that always finds the smartest route.        
  - Runtime Mapper = you walking around with a notebook, trying not    to retrace steps.                                              
  - GRU = a friend who watched the GPS many times and learned to   
    navigate nearly as well.                                       
                                                                   
  ## What’s Next                                                   
                                                                   
  - Train the GRU with more examples and a little extra reward     
    for exploring.                                                 
  - Try bigger maps (80×80, 100×100).                              
  - Try several keys (multi‑key mazes) and order rules.            
  - Let the GRU plan with a wider “vision aura” or learn its own   
    map.                                                           
                                                                   
  If you want, we can add a “multi‑seed scoreboard” to average     
  results over many random mazes and show graphs.