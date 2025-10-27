import torch

from orchestrator import Orchestrator
from config.collective_personas import persona_sequence


def main():
    # Example sizes; adjust as needed
    input_dim = 16
    plan_hidden = 32
    reason_hidden = 24

    orch = Orchestrator(input_dim=input_dim, plan_hidden=plan_hidden, reason_hidden=reason_hidden, track_emergence=True)
    orch.set_persona(persona_sequence(0, include_tom=True))
    orch.eval()

    batch = 2
    stimulus = torch.rand(batch, input_dim)
    symbols_in = [["TOK_1", "TOK_5"], ["TOK_3", "TOK_7"]]

    # Optionally load a saved comm checkpoint if present
    import os
    ckpt_path = os.path.join(os.path.dirname(__file__), 'checkpoints', 'comm_supervised.pt')
    if os.path.exists(ckpt_path):
        orch.load_comm(ckpt_path, map_location='cpu')

    out = orch.step(stimulus, symbols_in)

    print("Plan vector shape:", tuple(out['plan_vector'].shape))
    print("Reason vector shape:", tuple(out['reason_vector'].shape))
    print("Symbols out:", out['symbols_out'])
    print("Seq out (greedy):", out['seq_out'])
    # Also show nucleus sampling output
    seq_nucleus = orch.comm.generate(out['reason_vector'], max_len=6, greedy=False, top_k=10, top_p=0.9, temperature=0.8)
    print("Seq out (top-p):", seq_nucleus)


if __name__ == "__main__":
    main()
