"""Train agent with configuration randomization for better generalization."""
import os
import sys
import subprocess

def cleanup():
    """Remove old training artifacts."""
    files = ['metarl_demo_buffer.json', 'metarl_policy.json', 'metarl_env_configs.json']
    for f in files:
        if os.path.exists(f):
            os.remove(f)
            print(f"Removed {f}")
    print("✓ Cleanup complete\n")

def train_with_randomization():
    """Train KeyDoor with randomized configurations."""
    print("="*60)
    print("TRAINING WITH RANDOMIZATION")
    print("="*60)
    print("This will train the agent on KeyDoor with randomized")
    print("key/door positions each episode to enable generalization.\n")
    
    cmd = [
        sys.executable, "-m", "metarl.main",
        "--episodes", "30",
        "--task", "tier1_keydoor",
        "--start-level", "1",
        "--randomize-config"
    ]
    
    print(f"Command: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False, text=True)
    
    if result.returncode == 0:
        print("\n✓ Training complete!")
        return True
    else:
        print("\n✗ Training failed")
        return False

def test_generalization():
    """Test the trained agent on various configurations."""
    print("\n" + "="*60)
    print("TESTING GENERALIZATION")
    print("="*60)
    
    cmd = [sys.executable, "scripts/test_generalization.py"]
    subprocess.run(cmd, capture_output=False, text=True)

def main():
    print("\n" + "="*70)
    print(" GENERALIZATION TRAINING PIPELINE")
    print("="*70)
    print("\nThis script will:")
    print("1. Clean up old training artifacts")
    print("2. Train agent with randomized configurations (30 episodes)")
    print("3. Test generalization on various map sizes and positions")
    print("\nExpected outcome: Agent should generalize to new configurations")
    print("because it learned from diverse examples during training.")
    print("="*70 + "\n")
    
    input("Press Enter to start...")
    
    # Step 1: Cleanup
    cleanup()
    
    # Step 2: Train with randomization
    if train_with_randomization():
        # Step 3: Test generalization
        test_generalization()
    else:
        print("\nTraining failed. Skipping generalization test.")

if __name__ == "__main__":
    main()
