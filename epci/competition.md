Your described agent is quite sophisticated (especially in “less than a minute” on a 100×100 grid, with dynamic obstacles, key‐color ordering, backtracking, and manipulation). Whether it is strictly novel depends on details (e.g. how general it is, what assumptions you make, what “moving tiles” means, whether it’s deterministic or stochastic, etc.). But your idea is close in spirit to many existing domains and research directions. I’ll break down where your idea fits, what prior work touches similar problems, and what frameworks or methods you might compare against or build on.

Similar / Related Prior Work & Concepts

Here are several research threads and classical problems that resemble various aspects of your agent. Your design appears to integrate elements from multiple threads, which might increase your novelty.

Feature in your agent	Related domain / prior work	Notes & gaps relative to your design
Grid exploration, hazards, unknown map	Wumpus World, partially observable grid problems	The classic Wumpus World has an agent exploring a grid, avoiding hazards, finding treasure, and exiting. 
GeeksforGeeks
+1
 Your setting is richer (100×100, many keys, dynamic obstacles)
Search / planning with memory, backtracking	Classical planning, heuristic search, memory‐based planners	Planners often track visited states, backtrack, and plan for goal achievement
Novelty / exploration heuristics	Width‐based planning, novelty search, count‐based exploration	“Width-based” search prunes or prioritizes states by novelty (smallest new feature set) 
ijcai.org
+2
arxiv.org
+2
 Also, novelty‐based exploration in RL blends planning and sampling. 
imm.dtu.dk
+1

Dynamic environments or tile rearrangement	Rearrangement planning, block world, dynamic planning	If by “moving tiles” you allow rearrangement of the environment, that’s akin to rearrangement or manipulation planning (which is significantly harder)
Hierarchical or memory abstractions	Hierarchical planning, intrinsic motivation / memory models	Some works use hierarchical memory for planning in grid environments or symbolic abstractions. 
SpringerOpen
+1

Novelty / adaptation to changes	NovGrid framework, novelty adaptation in RL	NovGrid is a grid world framework to evaluate agent’s ability to respond to novelty (mechanics changes) 
arxiv.org

So your agent is not entirely off the map of existing research. But it might be novel in the precise combination of:

size (100×100),

speed (“less than a minute”),

dynamic obstacles and rearrangement,

key‐color sequence enforcement,

memory & backtracking strategies,

integration of exploration and goal tracking.

To claim novelty, you’d want to show that no existing agent (in literature or systems) does all of that under comparable constraints (map size, time bound, dynamic obstacles). You’d need a literature review to check.

Is It Likely Novel?

I wouldn’t say “no one has done anything like that” (because many related problems exist), but your particular composition likely has unpublished territory, especially regarding performance, constraints, or the “moving tiles / unlocking roads” component.

If your method is general (not handcrafted for your map), scalable, and efficient, it could be publishable as a novel algorithm or system in AI / planning / RL / robotics.

Frameworks or Methods You Could Compare With or Use / Compete Against

Here are frameworks, algorithmic paradigms, or systems you could compare your agent to (or reuse/extend):

Framework / Method	Why it’s relevant	Potential advantages / challenges
Classical Planning / Heuristic Search (A, Dijkstra, symbolic planners)*	You can formulate the problem as a planning problem (states = positions + keys collected, environment state)	These planners are very efficient for static maps, but struggle with dynamic or partially known maps
Width‐Based Search / Novelty‐guided Search	To guide exploration and prune redundant states, novelty heuristics can help make search tractable in large state spaces. 
ijcai.org
+2
arxiv.org
+2
	Effective when your state can be decomposed into features; might struggle when dynamics or rearrangements are involved
Reinforcement Learning + Intrinsic Rewards / Curiosity	Use intrinsic “novelty reward” (or count‐based) to drive exploration in unknown space. 
imm.dtu.dk
+2
proceedings.neurips.cc
+2
	RL may struggle with large sparse reward domains; combining with planning is often beneficial
Hybrid Planner + Learner (Neurosymbolic / Learning + Search)	Use a symbolic planner for high‐level plan, and a learned “bridge” or policy when the planner fails (novel states). For instance, “Learning to Bridge the Gap” uses a planner + RL hybrid. 
arxiv.org
	You get flexibility to handle novelty while retaining structured planning
Rearrangement / Manipulation Planning	If by “moving tiles” you allow manipulation of the environment, rearrangement planning (from robotics) is relevant	These are harder computationally; often involve combinatorial search or sampling
Benchmark frameworks / simulators	Compare with baselines from NovGrid or similar gridworld novelty benchmarks. 
arxiv.org
	Useful to test generalization, adaptation to novelty, etc.

Thus, in a paper or evaluation, one could set up baseline agents from (say) a width‐based planner, a pure RL agent with novelty reward, and a hybrid planner+learner. Then show your agent is faster, more robust, or scales better.