"""Create immutable per-invocation shell sources before starting a long job."""
from pathlib import Path
import uuid

ROOT = Path('/root/KL-in-LLM-RL')
ASSETS = Path('/root/autodl-tmp/KL-in-LLM-RL')

def frozen_launcher():
    folder = ASSETS/'launch_snapshots'/uuid.uuid4().hex
    folder.mkdir(parents=True)
    entry = folder/'train_frpo_reproduce.sh'
    content = (ROOT/'verl/rl-kl/train_frpo_reproduce.sh').read_text()
    old = 'SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)'
    assert old in content
    content = content.replace(old, 'SCRIPT_DIR=/root/KL-in-LLM-RL/verl/rl-kl', 1)
    entry.write_text(content)
    launcher = folder/'launch_frpo.sh'
    content = (ROOT/'launch_frpo.sh').read_text()
    old = 'ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)'
    assert old in content
    content = content.replace(old, 'ROOT=/root/KL-in-LLM-RL', 1)
    content = content.replace('$ROOT/verl/rl-kl/$ENTRY', str(entry))
    content = content.replace('$ROOT/launch_frpo.sh', str(launcher))
    launcher.write_text(content)
    return str(launcher)
