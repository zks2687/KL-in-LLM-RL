"""Read-only checks before submitting a long FRPO run; never logs credentials."""
import importlib
import os
from pathlib import Path
import sys

def main():
    failed = []
    modules = ('torch', 'ray', 'transformers', 'datasets', 'vllm', 'flash_attn',
               'flashinfer', 'swanlab', 'math_verify', 'verl')
    loaded = {}
    for name in modules:
        try:
            loaded[name] = importlib.import_module(name)
            print('OK', name, getattr(loaded[name], '__version__', ''))
        except Exception as exc:
            failed.append(name)
            print('FAIL', name, type(exc).__name__, str(exc))
    torch = loaded.get('torch')
    if torch is not None:
        count = torch.cuda.device_count()
        print('Visible GPUs:', count)
        if count < int(os.environ['N_GPUS']):
            failed.append('GPU count')
        if count and 'flash_attn' in loaded:
            try:
                q = torch.randn(1, 16, 2, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
                loaded['flash_attn'].flash_attn_func(q, q, q, causal=True).float().sum().backward()
                torch.cuda.synchronize()
                print('OK FlashAttention CUDA forward/backward')
            except Exception as exc:
                failed.append('FlashAttention kernel')
                print('FAIL FlashAttention kernel:', type(exc).__name__, str(exc))
    for key in ('MODEL_PATH', 'TRAIN_FILE', 'VAL_FILE'):
        if not Path(os.environ[key]).exists():
            failed.append(key)
            print('FAIL missing', key, os.environ[key])
    if 'transformers' in loaded:
        try:
            tokenizer = loaded['transformers'].AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'], local_files_only=True)
            assert tokenizer.chat_template, 'Model tokenizer has no chat template'
            assert tokenizer.apply_chat_template([{'role': 'user', 'content': '1+1=?'}], tokenize=False, add_generation_prompt=True)
            print('OK existing tokenizer chat template (unchanged)')
        except Exception as exc:
            failed.append('tokenizer')
            print('FAIL tokenizer:', str(exc))
    if os.environ.get('SWANLAB_MODE', 'cloud') == 'cloud' and not os.environ.get('SWANLAB_API_KEY'):
        failed.append('SwanLab key')
        print('FAIL missing SwanLab key')
    if 'verl' in loaded and 'math_verify' in loaded:
        try:
            from verl.utils.reward_score import default_compute_score
            assert default_compute_score('dapo_filter', r'\boxed{2}', '2') == 1.0
            print('OK math reward')
        except Exception as exc:
            failed.append('math reward')
            print('FAIL math reward:', type(exc).__name__, str(exc))
    if failed:
        print('PRECHECK FAILED:', ', '.join(failed))
        return 1
    print('PRECHECK PASSED (training itself has not run)')
    return 0

if __name__ == '__main__':
    sys.exit(main())
