Critical Issues
1. No Deep Learning Framework
Problem: The entire project uses pure Python lists for neural network operations (linear algebra, gradients, etc.). This is extremely inefficient and not scalable.

Evidence:

policy.py#13
self.W: List[List[float]] | None = None  # feat_dim x action_n
ssl_encoder.py#13
self.W: List[List[float]] | None = None  # embed_dim x feat_dim
Impact:

No GPU acceleration despite readme claiming "GPU-native: All modules run on CUDA tensors"
Manual gradient computation is error-prone
Cannot scale to real problems
Performance will be orders of magnitude slower
Recommendation: Migrate to PyTorch or JAX immediately. This is foundational.

2. Missing Dependency Management
Problem: No requirements.txt, pyproject.toml, or any dependency file exists.

Impact:

Project cannot be installed or reproduced
No version control for dependencies
Violates your own readme which mentions "PyTorch + Gymnasium + RLlib/cleanRL"
Recommendation: Create a requirements.txt with all dependencies and versions.

3. Visual LLM Hard Dependency
Problem: The system crashes if Visual LLM is not available:

interface.py#14-17
if not self.client.available():
    raise ValueError(
        "VisualLLM requires VLLM_BASE_URL or VLLM_HTTP_BASE to be set, or base_url provided."
    )
But it's called unconditionally in main loop:

main.py#112
vllm = VisualLLM()  # requires VLLM_BASE_URL or VLLM_HTTP_BASE
Impact: Cannot run the system without external Visual LLM service, making it non-functional for most users.

Recommendation: Make Visual LLM optional with graceful degradation or mock implementation.

Major Design Issues
4. Naive Policy Implementation
Problem: Policy uses greedy action selection instead of sampling:

policy.py#56-57
# greedy selection
return max(range(self.action_n), key=lambda a: p[a])
Impact:

No exploration during rollout
REINFORCE will have high variance
Contradicts the exploration-focused design philosophy
Recommendation: Sample from the distribution: random.choices(range(self.action_n), weights=p)[0]

5. Incorrect REINFORCE Implementation
Problem: The gradient computation is wrong:

policy.py#113
grad_logpi = (1.0 if a == a_taken else 0.0) - p[a]
This computes ∇log π(a|s) = (1[a=a_taken] - π(a)), which is incorrect. The correct gradient is just the indicator minus the probability for the taken action only.

Impact: Policy won't learn correctly; gradients are biased.

Recommendation: Fix to proper policy gradient computation or use a tested library.

6. Replay Buffer Has No Capacity Limit
Problem:

replay.py#8-9
def add(self, transitions: List[Dict[str, Any]]):
    self.traj.extend(transitions)
Impact: Memory will grow unbounded, eventually crashing the system.

Recommendation: Add max capacity with FIFO eviction or prioritized sampling.

7. Curriculum Scheduler is Trivial
Problem: The curriculum is just a counter with hardcoded task mapping:

scheduler.py#2-5
LEVEL_TASK = {
    0: "tier0_gridworld",
    1: "tier1_keydoor",
}
Impact:

No competence-based progression (contradicts readme)
No automatic scaffolding
No plateau detection
Doesn't implement any of the sophisticated curriculum logic described
Recommendation: Implement actual competence-based curriculum with rolling window metrics.

8. SSL Encoder Has Broken Contrastive Learning
Problem: The contrastive loss implementation is incorrect:

ssl_encoder.py#52-55
for d in range(self.embed_dim):
    grad = (z2[d] - z1[d])  # simplistic signal
    for j in range(len(x)):
        self.W[d][j] += self.lr * grad * x[j] * 0.01
This is not a proper contrastive loss gradient. It's just minimizing L2 distance between augmented views without proper normalization or temperature scaling.

Impact: SSL won't learn useful representations.

Recommendation: Implement proper SimCLR/MoCo loss with InfoNCE objective.